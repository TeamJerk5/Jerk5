"""
dataset.py — 종목별 binary classification dataset (success vs fail).

원본 npy shape:        (1, 3, T, V, 1)         ← root-relative meters (V=19: H36M 17 + barbell 2)
Dataset emit shape:    (M=1, T_target, V, C)
                       C=3                : angle_mode='none'
                       C=5 (3+2)          : angle_mode in {'all','elbow_only','elbow_amplify','elbow_amplify_ramp'}
                       C=8 (3+5)          : angle_mode='elbow_rich'
DataLoader stack:      (N, M, T, V, C)
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import LIFT_TYPES, SPLIT_NAMES, LABEL_NAMES, LENGTH_POLICIES, BY_LIFT_DIR


# ============================================================
# Lockout-relevant angle features (Phase 3) — H36M 17-joint layout
# 각 triplet (A, B, C) — B는 vertex joint
# ============================================================
ANGLE_TRIPLETS_ALL = [
    (14, 15, 16),  # R_elbow: R_shoulder - R_elbow - R_wrist
    (11, 12, 13),  # L_elbow: L_shoulder - L_elbow - L_wrist
    (1, 2, 3),     # R_knee:  R_hip - R_knee - R_ankle
    (4, 5, 6),     # L_knee:  L_hip - L_knee - L_ankle
    (8, 1, 2),     # R_hip:   thorax - R_hip - R_knee
    (8, 4, 5),     # L_hip:   thorax - L_hip - L_knee
    (10, 8, 0),    # trunk:   head - thorax - pelvis
]
ANGLE_TRIPLETS_ELBOW = [
    (14, 15, 16),  # R_elbow
    (11, 12, 13),  # L_elbow
]
H36M_HEAD = 10
H36M_PELVIS = 0

# Backward compat: 일부 외부 import가 이 이름을 참조
ANGLE_TRIPLETS = ANGLE_TRIPLETS_ALL

ANGLE_MODES_KNOWN = ('none', 'all', 'elbow_only', 'elbow_amplify', 'elbow_amplify_ramp', 'elbow_rich')


def _angle_per_vertex(coords, triplets):
    """coords (M, T, V, 3) → angle/π at vertex joints (sparse). Other joints = 0."""
    M, T, V, C = coords.shape
    out = np.zeros((M, T, V), dtype=coords.dtype)
    for a, b, c in triplets:
        ba = coords[:, :, a, :] - coords[:, :, b, :]
        bc = coords[:, :, c, :] - coords[:, :, b, :]
        dot = np.sum(ba * bc, axis=-1)
        ba_n = np.linalg.norm(ba, axis=-1)
        bc_n = np.linalg.norm(bc, axis=-1)
        cos_a = np.clip(dot / (ba_n * bc_n + 1e-8), -1.0, 1.0)
        out[:, :, b] = (np.arccos(cos_a) / np.pi).astype(coords.dtype)   # [0, 1]
    return out


def _amplify_log_inverse(x, eps=1e-3):
    """f(x) = -log(1 - x + eps). x ∈ [0, 1] → ~[0, 6.9].

    raw 각도 θ/π=0.0  → ~0.0
              θ/π=0.5  → ~0.69
              θ/π=0.94 → ~2.86  (170°)
              θ/π=0.99 → ~4.43  (178°)
              θ/π=1.0  → ~6.91  (180°, ε=1e-3 기준 상한)
    sigmoid보다 lockout 근처(170°~180°) saturation이 약해 amplify 강함.
    """
    return -np.log(1.0 - x + eps)


def _amplify_ramp(x, lo_deg=140.0, hi_deg=170.0):
    """Clamped linear ramp on normalized angle x = θ/π ∈ [0, 1].
    f(θ) = clip((θ - lo)/(hi - lo), 0, 1).  flat <lo, linear lo~hi, saturate >hi.

      θ=140° → 0.0,  150° → 0.333,  155° → 0.5,  160° → 0.667,  170° → 1.0
    log-inverse와 달리 lockout 변별 구간(140~170°)을 '균등'하게 증폭하고 그 밖은
    평탄. 출력 [0, 1] (log-inverse [0, 6.9]보다 작아 angle 채널 과지배 완화).
    raw 각도로 150↔160 차이 0.056 → ramp 0.333 (≈6× stretch).
    """
    lo, hi = lo_deg / 180.0, hi_deg / 180.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _forward_diff_T(arr):
    """arr (M, T, V) → (M, T, V) with forward diff along T axis. t=0 → 0."""
    out = np.zeros_like(arr)
    if arr.shape[1] > 1:
        out[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
    return out


def compute_angle_features(coords, mode='all',
                           sigmoid_slope=20.0, sigmoid_center_deg=178.0):
    """Compute sparse angle features. Vertex joints only — others = 0.

    Modes (returned channel count C_added):
      - 'all'            : 7 triplets, angle + velocity                      (C_added=2)
      - 'elbow_only'     : 2 elbow triplets, raw angle + velocity            (C_added=2)
      - 'elbow_amplify'  : 2 elbow triplets, log-inverse angle + velocity    (C_added=2)
      - 'elbow_rich'     : 2 elbow triplets, raw angle + vel + accel
                           + elbow→head proj on body axis + sigmoid emphasis (C_added=5)

    Input:  coords (M, T, V=17, 3)
    Output: (M, T, V=17, C_added)
    """
    M, T, V, C = coords.shape
    # 19노드 (skel 17 + barbell 2) 입력 허용. angle은 17 vertex에만 정의되므로
    # barbell 노드(17, 18)에는 0이 채워짐 (_angle_per_vertex가 V 기준 out 생성).
    assert C == 3 and V in (17, 19), f"unexpected coord shape {coords.shape}"

    if mode == 'all':
        triplets = ANGLE_TRIPLETS_ALL
    elif mode in ('elbow_only', 'elbow_amplify', 'elbow_amplify_ramp', 'elbow_rich'):
        triplets = ANGLE_TRIPLETS_ELBOW
    else:
        raise ValueError(f"unknown angle mode {mode!r}; valid: {ANGLE_MODES_KNOWN}")

    angle = _angle_per_vertex(coords, triplets)            # (M, T, V), sparse
    velocity = _forward_diff_T(angle)                       # velocity from RAW angle

    vertex_mask = np.zeros(V, dtype=bool)
    for _, b, _ in triplets:
        vertex_mask[b] = True
    vmask = vertex_mask[None, None, :].astype(coords.dtype)

    if mode == 'elbow_amplify':
        angle_feat = _amplify_log_inverse(angle).astype(coords.dtype) * vmask
    elif mode == 'elbow_amplify_ramp':
        angle_feat = _amplify_ramp(angle).astype(coords.dtype) * vmask
    else:
        angle_feat = angle * vmask

    velocity = velocity * vmask

    if mode == 'elbow_rich':
        accel = _forward_diff_T(velocity) * vmask
        # 신체 축 = head - pelvis (정규화, frame별). elbow→head 벡터를 이 축에 투영.
        body_axis = coords[:, :, H36M_HEAD, :] - coords[:, :, H36M_PELVIS, :]      # (M, T, 3)
        body_axis_norm = body_axis / (np.linalg.norm(body_axis, axis=-1, keepdims=True) + 1e-8)
        proj = np.zeros((M, T, V), dtype=coords.dtype)
        for _, b, _ in triplets:
            rel = coords[:, :, b, :] - coords[:, :, H36M_HEAD, :]                  # (M, T, 3)
            proj[:, :, b] = np.sum(rel * body_axis_norm, axis=-1)
        # Sigmoid emphasis: 178° 근처에서 가파른 전환 (slope tunable)
        center_norm = sigmoid_center_deg / 180.0
        sigm = (1.0 / (1.0 + np.exp(-sigmoid_slope * (angle - center_norm))))
        sigm = sigm.astype(coords.dtype) * vmask
        return np.stack([angle_feat, velocity, accel, proj, sigm], axis=-1)   # (M, T, V, 5)

    return np.stack([angle_feat, velocity], axis=-1)                          # (M, T, V, 2)


def angle_mode_channel_count(mode):
    """Added channel count for a given angle_mode."""
    if mode in ('none', None):
        return 0
    if mode in ('all', 'elbow_only', 'elbow_amplify', 'elbow_amplify_ramp'):
        return 2
    if mode == 'elbow_rich':
        return 5
    raise ValueError(f"unknown angle mode {mode!r}; valid: {ANGLE_MODES_KNOWN}")


# ============================================================
# Length policy — clip 시간축을 target_T로 정규화
# ============================================================
def _subsample(arr, target_T):
    """T > target_T: 균등 인덱스 round down-sample."""
    T = arr.shape[1]
    indices = np.linspace(0, T - 1, target_T).round().astype(np.int64)
    return arr[:, indices, :, :]


def _stretch_linear(arr, target_T):
    """T < target_T: 인접 두 프레임 사이 선형 보간."""
    T = arr.shape[1]
    indices_f = np.linspace(0, T - 1, target_T)
    i_floor = np.floor(indices_f).astype(np.int64)
    i_ceil = np.minimum(i_floor + 1, T - 1)
    alpha = (indices_f - i_floor).astype(arr.dtype)[None, :, None, None]
    out = (1.0 - alpha) * arr[:, i_floor, :, :] + alpha * arr[:, i_ceil, :, :]
    return out.astype(arr.dtype, copy=False)


def _edge_pad_post(arr, target_T):
    """T < target_T: 마지막 프레임 post-반복."""
    pad_block = np.repeat(arr[:, -1:, :, :], target_T - arr.shape[1], axis=1)
    return np.concatenate([arr, pad_block], axis=1)


def _front_pad_pre(arr, target_T):
    """T < target_T: 첫 프레임 pre-반복."""
    pad_block = np.repeat(arr[:, :1, :, :], target_T - arr.shape[1], axis=1)
    return np.concatenate([pad_block, arr], axis=1)


def apply_length_policy(arr, target_T, policy):
    """arr (3, T, 17, 1) → (3, target_T, 17, 1)."""
    T = arr.shape[1]
    if T == target_T:
        return arr
    if T > target_T:
        return _subsample(arr, target_T)
    if policy == "stretch":
        return _stretch_linear(arr, target_T)
    if policy == "edge_pad":
        return _edge_pad_post(arr, target_T)
    if policy == "front_pad":
        return _front_pad_pre(arr, target_T)
    raise ValueError(f"unknown length_policy: {policy!r}")


# ============================================================
# Dataset
# ============================================================
class WeightliftingDataset(Dataset):
    """종목별 binary classification dataset (success vs fail).

    두 모드:
      A) folder: csv_path=None → BY_LIFT_DIR/{lift}/{split}/{label}/*.npy 스캔
      B) csv:    csv_path 지정 → CSV의 path_col(default: npy_path) 직접 로드
    """
    def __init__(self, lift_type, split, target_T,
                 length_policy="stretch", csv_path=None, path_col=None,
                 add_angle_features=False, angle_mode='none',
                 sigmoid_slope=20.0, sigmoid_center_deg=178.0,
                 num_classes=2, subtype_csv_path=None):
        assert lift_type in LIFT_TYPES, lift_type
        assert split in SPLIT_NAMES, split
        assert length_policy in LENGTH_POLICIES, length_policy
        # Backward compat: add_angle_features=True ↔ angle_mode='all'
        if add_angle_features and angle_mode in ('none', None):
            angle_mode = 'all'
        if angle_mode not in ANGLE_MODES_KNOWN:
            raise ValueError(f"unknown angle_mode {angle_mode!r}; valid: {ANGLE_MODES_KNOWN}")
        self.lift_type = lift_type
        self.split = split
        self.target_T = target_T
        self.length_policy = length_policy
        self.angle_mode = angle_mode
        self.sigmoid_slope = sigmoid_slope
        self.sigmoid_center_deg = sigmoid_center_deg
        self.num_classes = num_classes
        # backward-compat shim — 기존 코드가 self.add_angle_features 읽어도 깨지지 않게
        self.add_angle_features = angle_mode != 'none'
        self.samples = []      # (path, label)
        self.subtypes = []     # parallel list, subtype_str per sample (None if 2-class)

        # Subtype mapping (for 3-class label or oversampling sampler)
        # 매핑: success_fail==success → 'success'
        #       failure_subtype 있으면 그 값 ('fail_drop' / 'fail_etc')
        #       fail이면서 subtype NaN → 'fail_unlabeled'
        self._subtype_map = None
        if subtype_csv_path is not None:
            sub_df = pd.read_csv(subtype_csv_path, encoding='utf-8-sig')
            def _to_subtype(row):
                if row['success_fail'] == 'success':
                    return 'success'
                sub = row.get('failure_subtype')
                if isinstance(sub, str) and sub:
                    return sub
                return 'fail_unlabeled'
            sub_df['_sub'] = sub_df.apply(_to_subtype, axis=1)
            self._subtype_map = dict(zip(sub_df['clip_name'], sub_df['_sub']))

        if csv_path is not None:
            df = pd.read_csv(csv_path)
            if path_col is None:
                path_col = ("dest_path"
                            if "dest_path" in df.columns and df["dest_path"].notna().all()
                            else "npy_path")
            if path_col not in df.columns:
                raise KeyError(f"path column {path_col!r} not in CSV {csv_path}")
            for _, row in df.iterrows():
                p = row[path_col]
                if not isinstance(p, str) or not os.path.exists(p):
                    raise FileNotFoundError(f"missing npy: {p} (csv={csv_path})")
                binary_label = int(row["label"])
                cn = row.get("clip_name") if "clip_name" in df.columns else None
                sub = self._subtype_map.get(cn) if (self._subtype_map and cn) else None
                if num_classes == 3:
                    # 0=fail_drop, 1=fail_etc, 2=success
                    if sub == 'fail_etc':
                        lab = 1
                    elif sub == 'success' or binary_label == 1:
                        lab = 2
                    else:  # fail_drop, fail_unlabeled, or unknown fail
                        lab = 0
                else:
                    lab = binary_label
                self.samples.append((p, lab))
                self.subtypes.append(sub)
        else:
            for label_idx, label_name in enumerate(LABEL_NAMES):
                d = os.path.join(BY_LIFT_DIR, lift_type, split, label_name)
                if not os.path.isdir(d):
                    raise FileNotFoundError(f"missing dir: {d}")
                for fn in sorted(os.listdir(d)):
                    if fn.endswith(".npy"):
                        self.samples.append((os.path.join(d, fn), label_idx))
                        self.subtypes.append(None)

        if len(self.samples) == 0:
            raise RuntimeError(f"no samples in {lift_type}/{split} (csv={csv_path})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path)[0]                                  # (3, T, 17, 1)
        arr = apply_length_policy(arr, self.target_T, self.length_policy)
        arr = np.transpose(arr, (3, 1, 2, 0))                   # (1, T, 17, 3)
        if self.angle_mode != 'none':
            ang = compute_angle_features(arr, mode=self.angle_mode,
                                         sigmoid_slope=self.sigmoid_slope,
                                         sigmoid_center_deg=self.sigmoid_center_deg)
            arr = np.concatenate([arr, ang], axis=-1)           # (1, T, 17, 3+C_added)
        return torch.from_numpy(arr.copy()).float(), label

    def class_counts(self):
        if self.num_classes == 3:
            c = [0, 0, 0]
            for _, lab in self.samples:
                c[lab] += 1
            return {"fail_drop": c[0], "fail_etc": c[1], "success": c[2]}
        c = [0, 0]
        for _, lab in self.samples:
            c[lab] += 1
        return {"fail": c[0], "success": c[1]}

    def subtype_counts(self):
        """Count by subtype string (independent of num_classes mode). For diagnostics."""
        from collections import Counter
        return dict(Counter(self.subtypes))

    def sample_weights(self, weight_fail_etc=8.0, weight_fail_drop=1.0, weight_success=1.0,
                       weight_fail_unlabeled=1.0):
        """Per-sample weights for torch.utils.data.WeightedRandomSampler.

        Default oversamples fail_etc 8× — roughly balancing minority class against fail_drop in
        expectation (fail_drop:fail_etc ≈ 7:1 in merged labels).
        Returns list[float] of len == len(self.samples)."""
        w_by_sub = {
            'fail_etc': weight_fail_etc,
            'fail_drop': weight_fail_drop,
            'fail_unlabeled': weight_fail_unlabeled,
            'success': weight_success,
        }
        out = []
        for (_, lab), sub in zip(self.samples, self.subtypes):
            if sub in w_by_sub:
                out.append(w_by_sub[sub])
            else:
                # subtype unknown: fallback to label-based default
                out.append(weight_success if lab in (1, 2) else weight_fail_drop)
        return out
