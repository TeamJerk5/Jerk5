"""STGCN++ 19-node C=5 elbow-amplify 5-fold ensemble inference.

Re-uses upstream ``model.STGCNPlusPlusClassifier`` and the dataset's
length-policy / angle-feature transforms so that the inference pipeline
matches training exactly. No model surgery here.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch

from configs.paths import (
    GCN_ANGLE_MODE,
    GCN_LENGTH_POLICY,
    GCN_NUM_FOLDS,
    GCN_TARGET_T,
    add_gcn_paths_to_sys,
    gcn_fold_ckpt,
)


SIGMOID_SLOPE = 20.0          # share_19node_best_ckpt README.md
SIGMOID_CENTER_DEG = 178.0


@dataclass
class InferenceResult:
    lift: str
    fold_probs: np.ndarray          # (num_folds, num_classes) softmax per fold
    ensemble_probs: np.ndarray      # (num_classes,) averaged
    predicted_class: int            # argmax(ensemble_probs)
    class_labels: List[str]         # ["fail", "success"] for 2-class

    @property
    def fail_prob(self) -> float:
        return float(self.ensemble_probs[0])

    @property
    def success_prob(self) -> float:
        return float(self.ensemble_probs[1])

    @property
    def verdict(self) -> str:
        return "PASS" if self.predicted_class == 1 else "NO LIFT"


def _prepare_input_tensor(npy_path: Path, target_T: int) -> torch.Tensor:
    add_gcn_paths_to_sys()
    from dataset import apply_length_policy, compute_angle_features

    arr = np.load(npy_path)                                    # (1, 3, T, 19, 1)
    if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[1] != 3 or arr.shape[3] != 19:
        raise ValueError(f"unexpected 19-node npy shape: {arr.shape}")
    arr = arr[0]                                               # (3, T, 19, 1)
    arr = apply_length_policy(arr, target_T, GCN_LENGTH_POLICY)
    arr = np.transpose(arr, (3, 1, 2, 0))                      # (1, T, 19, 3)
    ang = compute_angle_features(
        arr,
        mode=GCN_ANGLE_MODE,
        sigmoid_slope=SIGMOID_SLOPE,
        sigmoid_center_deg=SIGMOID_CENTER_DEG,
    )
    arr = np.concatenate([arr, ang], axis=-1)                  # (1, T, 19, 5)
    tensor = torch.from_numpy(arr.copy()).float().unsqueeze(0)  # (N=1, M=1, T, V, C=5)
    return tensor


def _build_model(num_classes: int = 2, in_channels: int = 5) -> torch.nn.Module:
    add_gcn_paths_to_sys()
    from model import STGCNPlusPlusClassifier
    return STGCNPlusPlusClassifier(num_classes=num_classes, in_channels=in_channels)


def _load_ckpt_into(model: torch.nn.Module, ckpt_path: Path, device: str) -> None:
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model" in state and "state_dict" not in state:
        state = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)


# (lift, device) -> [fold0_model, ...]. 부팅 백그라운드 예열 + 본 분석이 공유한다.
# 캐시가 없으면 매 분석마다 _build_model + torch.load×5fold 를 다시 치러
# 첫 분석 classify 가 ~8.8s (측정) 걸렸다. 미리 로드해 두면 forward 만 남아 ~1s.
_model_cache: dict = {}
_model_lock = threading.Lock()


def _load_models(lift: str, device: str = "cuda") -> List[torch.nn.Module]:
    """5-fold 판정 모델을 빌드 + ckpt 로드해 캐시(프로세스당 1회). 같은 모델
    인스턴스를 fold 별로 상주시켜, 본 분석은 forward 만 돌면 된다. thread-safe:
    부팅 백그라운드 예열 스레드와 본 분석이 동시에 불러도 한 번만 로드한다."""
    key = (lift, device)
    cached = _model_cache.get(key)
    if cached is not None:
        return cached
    if lift not in GCN_TARGET_T:
        raise ValueError(f"unknown lift {lift!r}; expected snatch or clean_jerk")
    with _model_lock:
        cached = _model_cache.get(key)        # double-checked locking
        if cached is not None:
            return cached
        models: List[torch.nn.Module] = []
        for k in range(GCN_NUM_FOLDS):
            ckpt = gcn_fold_ckpt(lift, k)
            if not ckpt.exists():
                raise FileNotFoundError(f"missing fold ckpt: {ckpt}")
            m = _build_model().to(device)
            _load_ckpt_into(m, ckpt, device)
            m.eval()
            models.append(m)
        _model_cache[key] = models
        return models


def run_inference(
    npy_19node_path: Path,
    lift: str,
    device: str = "cuda",
    num_folds: int = GCN_NUM_FOLDS,
) -> InferenceResult:
    if lift not in GCN_TARGET_T:
        raise ValueError(f"unknown lift {lift!r}; expected snatch or clean_jerk")
    target_T = GCN_TARGET_T[lift]

    x = _prepare_input_tensor(Path(npy_19node_path), target_T).to(device)

    models = _load_models(lift, device)                        # 캐시(부팅 예열) 재사용
    fold_probs: List[np.ndarray] = []
    with torch.no_grad():
        for model in models[:num_folds]:
            logits = model(x)                                  # (1, num_classes)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            fold_probs.append(probs)

    fold_arr = np.stack(fold_probs, axis=0)                    # (K, 2)
    ensemble = fold_arr.mean(axis=0)
    return InferenceResult(
        lift=lift,
        fold_probs=fold_arr,
        ensemble_probs=ensemble,
        predicted_class=int(np.argmax(ensemble)),
        class_labels=["fail", "success"],
    )
