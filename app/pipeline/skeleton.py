"""Skeleton extraction — NLF single-forward (replaces the v7 step1-4 pipeline).

One ``detect_poses_batched`` call (weights = h36m_17 ⊕ coco_19) yields, per frame:
  * H36M-17 3D  -> keypoints_3d (overlay depth) + skeleton_stgcn (root-rel meters)
  * COCO-17 2D  -> keypoints_2d (barbell alignment + overlay; COCO indices)

Output contract is identical to the old v7 pipeline so barbell merge / overlay /
GCN inference are unchanged:
  keypoints_2d        (T, 17, 3)  COCO 17, image px + conf
  keypoints_3d(_ref)  (T, 17, 3)  H36M 17, camera-space mm
  skeleton_stgcn      (1, 3, T, 17, 1)  H36M 17, root-relative meters
"""
from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from configs.paths import NLF_CHECKPOINT


# barbell overlay 색 (BGR) — cotracker_seed_track.py 와 동일 톤.
_BARBELL_L_COLOR = (60, 220, 80)
_BARBELL_R_COLOR = (40, 180, 240)
_BARBELL_BAR_COLOR = (200, 200, 200)

# NLF detect params (schema-verified)
_FOV_DEG = 55.0
_DET_THRESH = 0.3
_INTERNAL_BATCH = 64
_NUM_AUG = 1
_FRAME_BATCH = 8
_UNIT_MM = 1000.0

# coco_19 (NLF) -> standard COCO-17 ordering. coco_19 names:
#   [neck,nose,pelv,lsho,lelb,lwri,lhip,lkne,lank,rsho,relb,rwri,rhip,rkne,rank,leye,lear,reye,rear]
# COCO-17: nose,leye,reye,lear,rear,lsho,rsho,lelb,relb,lwri,rwri,lhip,rhip,lkne,rkne,lank,rank
_COCO17_FROM_COCO19 = [1, 15, 17, 16, 18, 3, 9, 4, 10, 5, 11, 6, 12, 7, 13, 8, 14]

_nlf_cache: dict = {}
_warmup_thread: Optional[threading.Thread] = None


def _transcode_to_h264(path: Path) -> None:
    """OpenCV mp4v 출력을 브라우저 호환 H.264 로 in-place 변환."""
    tmp = path.with_name(path.stem + ".h264.mp4")
    cmd = [
        "ffmpeg", "-y", "-i", str(path),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an",
        str(tmp),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    path.unlink()
    tmp.rename(path)


def _load_nlf(device: str):
    """Load NLF once per process; return (model, weights) where weights cover
    36 joints = h36m_17 (0:17) ⊕ coco_19 (17:36)."""
    import torch
    import torchvision  # noqa: F401  (registers ops the torchscript needs)

    if device in _nlf_cache:
        return _nlf_cache[device]
    # near-lossless inference speedups (Ada):
    #  - cudnn.benchmark: autotune conv algos (same math; 결과 불변).
    #    측정상 True/False 가 NLF prewarm·분석 속도에 차이 거의 없었음
    #    (주 비용은 cudnn autotune 이 아니라 TorchScript 첫 forward).
    #  - TF32 matmul: ~sub-mm precision change, faster GEMMs
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = torch.jit.load(str(NLF_CHECKPOINT), map_location=device).eval()
    cano = model.crop_model.canonical_locs()
    h_inds = model.per_skeleton_indices["h36m_17"]
    c_inds = model.per_skeleton_indices["coco_19"]
    both = torch.cat([cano[h_inds], cano[c_inds]], 0)        # (36, 3)
    weights = model.get_weights_for_canonical_points(both)
    _nlf_cache[device] = (model, weights)
    return model, weights


def _dummy_batch(device):
    """워밍업용 더미 배치 — 실제 추출과 동일한 _FRAME_BATCH 크기로 만든다.
    1프레임만 워밍업하면 cudnn autotune 이 N=1 모양에만 맞춰져, 실제 8프레임
    첫 배치에서 autotune 이 재발 → 첫 분석이 느려진다(측정: skeleton 첫 분석
    4.6s→146s, mesh 16s→171s). 그래서 반드시 _FRAME_BATCH 로 예열한다."""
    import glob
    import os
    import numpy as np
    import cv2
    import torch

    frame = None
    # 워밍업 더미: 실제 클립 첫 프레임이면 autotune 정확도↑, 없으면 zeros fallback.
    # JERK5_WARMUP_CLIPS(glob 패턴) 환경변수로 지정, 미설정 시 zeros 사용.
    warmup_glob = os.environ.get("JERK5_WARMUP_CLIPS", "")
    clips = sorted(glob.glob(warmup_glob)) if warmup_glob else []
    if clips:
        cap = cv2.VideoCapture(clips[0])
        ok, fr = cap.read()
        cap.release()
        if ok:
            frame = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    return (torch.from_numpy(np.stack([frame] * _FRAME_BATCH, 0))
            .permute(0, 3, 1, 2).contiguous().to(device))


def _warm_poses(model, weights, device):
    """판정 head(detect_poses) 예열 — 부팅 시 동기. TorchScript 프로파일링
    executor 도 몇 회 forward 후에야 최적화되므로 2회 반복한다."""
    import torch
    bt = _dummy_batch(device)
    with torch.inference_mode():
        for _ in range(2):
            model.detect_poses_batched(
                bt, weights=weights, default_fov_degrees=_FOV_DEG, num_aug=_NUM_AUG,
                detector_threshold=_DET_THRESH, internal_batch_size=_INTERNAL_BATCH)
    if device == "cuda":
        torch.cuda.synchronize()


def _warm_smpl(model, device):
    """mesh head(detect_smpl) 예열 — 백그라운드. 같은 batch=_FRAME_BATCH 로 2회."""
    import torch
    bt = _dummy_batch(device)
    with torch.inference_mode():
        for _ in range(2):
            model.detect_smpl_batched(
                bt, default_fov_degrees=_FOV_DEG, model_name="smplx", num_aug=_NUM_AUG,
                detector_threshold=_DET_THRESH, internal_batch_size=_INTERNAL_BATCH)
    if device == "cuda":
        torch.cuda.synchronize()


def _background_warmup(device):
    """부팅 후 백그라운드 예열: mesh head(detect_smpl) + GCN 5-fold 판정 모델.
    본 분석 진입 전(_run_nlf / extract_smplx_verts)에서 wait_for_warmup() 으로
    join 되므로, 분석 forward 와 예열 forward 가 같은 모델에서 동시에 실행되는
    일은 없다(직렬화 → deadlock 방지)."""
    model, _ = _load_nlf(device)
    _warm_smpl(model, device)
    # GCN 판정 모델(5-fold × lift)을 미리 로드 → 첫 분석 classify 8.8s→~1s.
    # (smpl 예열 뒤 순차 실행이라 NLF forward 와 겹치지 않는다.)
    try:
        from pipeline.gcn_inference import _load_models
        from pipeline.config import LIFT_CONFIG
        for lift in LIFT_CONFIG:
            _load_models(lift, device)
    except Exception:
        pass


def warmup_nlf(device: str = "cuda"):
    """판정 head(detect_poses)는 부팅 시 동기 예열(이후 판정 즉시 가능), mesh
    head(detect_smpl)와 GCN 판정 모델은 백그라운드 스레드에서 예열한다. 백그라운드
    예열은 사용자가 업로드/메타 입력하는 동안 끝나므로, 본 분석은 모든 단계가 warm
    상태(skeleton 4.6s · mesh 16s · classify ~1s)로 돈다. cold 회피가 본 분석
    시간 단축의 핵심이다(예: mesh cold 168s → warm 16s)."""
    global _warmup_thread
    model, weights = _load_nlf(device)
    _warm_poses(model, weights, device)
    _warmup_thread = threading.Thread(
        target=_background_warmup, args=(device,),
        name="nlf-bg-warmup", daemon=True)
    _warmup_thread.start()
    return True


def wait_for_warmup(timeout: Optional[float] = None) -> None:
    """본 분석의 NLF forward 직전에 호출 — 백그라운드 예열(smpl/gcn) 완료를
    보장해 예열 forward 와 분석 forward 가 같은 모델에서 동시에 실행되지 않게
    한다. 예열이 이미 끝났으면 즉시 통과(거의 항상 이 경우)."""
    t = _warmup_thread
    if t is not None and t.is_alive():
        t.join(timeout)


def extract_smplx_verts(video_path, out_dir, device="cuda", batch=_FRAME_BATCH, stride=5,
                        frames=None, fps=None):
    """In-process SMPL-X vertex extraction (mesh viewer), reusing the cached NLF
    model (no 2nd NLF process -> no deadlock). Mesh is visual-only, so we run NLF
    on every `stride`-th frame and LINEARLY INTERPOLATE the 10475 verts to full
    rate (~stride x fewer NLF calls; 60fps playback stays smooth). Judging is
    unaffected (skeleton step is separate and full-rate). `frames` may be a
    pre-decoded RGB list (shared decode). Saves verts_mm.npy + meta.json."""
    import json
    import numpy as np
    import torch

    wait_for_warmup()  # 백그라운드 예열(smpl) 완료 보장 — 동시 forward 방지
    model, _ = _load_nlf(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if frames is None:
        frames, fps = read_frames(video_path)
    if fps is None:
        fps = 60.0
    T = len(frames)
    stride = max(1, int(stride))
    sample_idx = list(range(0, T, stride))
    if sample_idx[-1] != T - 1:
        sample_idx.append(T - 1)                      # always include last frame
    sidx = np.array(sample_idx)
    S = len(sidx)

    sparse = None
    last = None
    n_no = 0
    for s in range(0, S, batch):
        e = min(s + batch, S)
        bt = (torch.from_numpy(np.stack([frames[sidx[k]] for k in range(s, e)], 0))
              .permute(0, 3, 1, 2).contiguous().to(device))
        with torch.inference_mode():
            pred = model.detect_smpl_batched(
                bt, default_fov_degrees=_FOV_DEG, model_name="smplx",
                num_aug=_NUM_AUG, detector_threshold=_DET_THRESH,
                internal_batch_size=_INTERNAL_BATCH)
        for i in range(e - s):
            boxes = pred["boxes"][i]
            if boxes.shape[0] == 0:
                n_no += 1
                if sparse is not None and last is not None:
                    sparse[s + i] = last
                continue
            mi = int((boxes[:, 2] * boxes[:, 3]).argmax())       # argmax on GPU
            v = pred["vertices3d"][i][mi].detach().cpu().numpy()
            if sparse is None:
                sparse = np.zeros((S, v.shape[0], 3), dtype=np.float32)
            sparse[s + i] = v
            last = v.copy()
        del bt, pred
    if device == "cuda":
        torch.cuda.synchronize()
    if sparse is None:
        raise RuntimeError("no person detected for mesh extraction")
    nz = np.where(np.abs(sparse).reshape(S, -1).sum(1) > 0)[0]
    if len(nz):
        sparse[:nz[0]] = sparse[nz[0]]

    # linear-interpolate sparse keyframes -> full T (vectorized)
    if stride == 1:
        verts = sparse
    else:
        x = np.arange(T)
        hi = np.searchsorted(sidx, x, side="left").clip(1, S - 1)
        lo = hi - 1
        denom = (sidx[hi] - sidx[lo]).astype(np.float32)
        denom[denom == 0] = 1.0
        w = ((x - sidx[lo]) / denom).astype(np.float32)[:, None, None]
        verts = (sparse[lo] + (sparse[hi] - sparse[lo]) * w).astype(np.float32)

    np.save(out_dir / "verts_mm.npy", verts)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"fps": float(fps), "T": int(T), "V": int(verts.shape[1]),
                   "model_name": "smplx", "n_no_det": int(n_no),
                   "stride": stride, "sampled_frames": int(S),
                   "unit": "camera-space mm"}, f, indent=2)
    return out_dir / "verts_mm.npy"


def _to_stgcn_format_meters(kp3d_mm):
    """H36M raw camera mm -> (1, 3, T, 17, 1) root-relative METERS (v7 convention)."""
    import numpy as np
    pelv = kp3d_mm[:, 0:1, :]                       # (T,1,3)
    rel_m = (kp3d_mm - pelv) / _UNIT_MM             # (T,17,3) meters
    out = rel_m.transpose(2, 0, 1)[:, :, :, None]   # (3,T,17,1)
    return out[None].astype(np.float32)             # (1,3,T,17,1)


def read_frames(video_path):
    """Decode a clip once -> (list[RGB ndarray], fps). Shared by skeleton + mesh
    extraction so the video is decoded only once per analysis."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, float(fps)


def _run_nlf(model, weights, frames, device, batch=_FRAME_BATCH, stride=1, progress=None):
    """Return (kp2d_coco (T,17,3), kp3d_h36m (T,17,3) mm, T, n_no_det).
    `frames` is a pre-decoded RGB list. stride>1: run NLF on every stride-th
    frame and linearly interpolate joints to full T (speed; validate verdict)."""
    import numpy as np
    import torch

    wait_for_warmup()  # 백그라운드 예열(smpl/gcn) 완료 보장 — 동시 forward 방지
    T = len(frames)
    stride = max(1, int(stride))
    sidx = list(range(0, T, stride))
    if sidx[-1] != T - 1:
        sidx.append(T - 1)
    sidx = np.array(sidx)
    S = len(sidx)
    skp2d = np.zeros((S, 17, 3), dtype=np.float32)   # COCO 17 (sampled)
    skp3d = np.zeros((S, 17, 3), dtype=np.float32)   # H36M 17 mm (sampled)
    last2d = last3d = None
    n_no_det = 0
    for s in range(0, S, batch):
        e = min(s + batch, S)
        bt = (torch.from_numpy(np.stack([frames[sidx[k]] for k in range(s, e)], 0))
              .permute(0, 3, 1, 2).contiguous().to(device))
        with torch.inference_mode():
            pred = model.detect_poses_batched(
                bt, weights=weights, default_fov_degrees=_FOV_DEG,
                num_aug=_NUM_AUG, detector_threshold=_DET_THRESH,
                internal_batch_size=_INTERNAL_BATCH,
            )
        for i in range(e - s):
            boxes = pred["boxes"][i]
            if boxes.shape[0] == 0:
                n_no_det += 1
                if last2d is not None:
                    skp2d[s + i] = last2d; skp3d[s + i] = last3d
                continue
            mi = int((boxes[:, 2] * boxes[:, 3]).argmax())       # argmax on GPU
            p2d = pred["poses2d"][i][mi].detach().cpu().numpy()   # (36,2) selected only
            p3d = pred["poses3d"][i][mi].detach().cpu().numpy()   # (36,3)
            unc = pred["uncertainties"][i][mi].detach().cpu().numpy()  # (36,)
            coco19_2d = p2d[17:36]; coco19_unc = unc[17:36]
            skp2d[s + i, :, :2] = coco19_2d[_COCO17_FROM_COCO19]
            skp2d[s + i, :, 2] = np.exp(-coco19_unc[_COCO17_FROM_COCO19])
            skp3d[s + i] = p3d[:17]                                # h36m 3D mm
            last2d = skp2d[s + i].copy(); last3d = skp3d[s + i].copy()
        del bt, pred
        if progress is not None:
            progress(min(1.0, e / S))
    if device == "cuda":
        torch.cuda.synchronize()

    if stride == 1:
        return skp2d, skp3d, T, n_no_det
    # linear-interpolate sampled joints -> full T (vectorized)
    x = np.arange(T)
    hi = np.searchsorted(sidx, x, side="left").clip(1, S - 1)
    lo = hi - 1
    denom = (sidx[hi] - sidx[lo]).astype(np.float32); denom[denom == 0] = 1.0
    w = ((x - sidx[lo]) / denom).astype(np.float32)[:, None, None]
    kp2d = (skp2d[lo] + (skp2d[hi] - skp2d[lo]) * w).astype(np.float32)
    kp3d = (skp3d[lo] + (skp3d[hi] - skp3d[lo]) * w).astype(np.float32)
    return kp2d, kp3d, T, n_no_det


def visualize_with_barbell(
    video_path: Path,
    keypoints_2d_path: Path,
    keypoints_3d_refined_path: Path,
    barbell_csv_path: Path,
    output_path: Path,
) -> None:
    """Skeleton + barbell(L/R + bar) 합성 overlay 영상 생성."""
    import cv2
    import numpy as np
    import pandas as pd

    from pipeline.skeleton_overlay import draw_skeleton_on_frame

    keypoints_2d = np.load(keypoints_2d_path)
    keypoints_3d = (
        np.load(keypoints_3d_refined_path)
        if Path(keypoints_3d_refined_path).exists() else None
    )

    df = pd.read_csv(barbell_csv_path)
    df["frame_idx"] = df["frame_idx"].astype(int)
    by_frame = {int(t): grp for t, grp in df.groupby("frame_idx")}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame_idx >= len(keypoints_2d):
            break

        kp2d = keypoints_2d[frame_idx]
        kp3d = keypoints_3d[frame_idx] if keypoints_3d is not None else None
        vis = draw_skeleton_on_frame(frame, kp2d, kp3d, frame_idx)

        grp = by_frame.get(frame_idx)
        if grp is not None:
            L = grp[grp["side"] == "L"]
            R = grp[grp["side"] == "R"]
            Lp = Rp = None
            L_vis = R_vis = False
            if len(L):
                row = L.iloc[0]
                if not (np.isnan(row.x) or np.isnan(row.y)):
                    Lp = (int(row.x), int(row.y))
                    L_vis = bool(row.visible)
            if len(R):
                row = R.iloc[0]
                if not (np.isnan(row.x) or np.isnan(row.y)):
                    Rp = (int(row.x), int(row.y))
                    R_vis = bool(row.visible)
            if Lp is not None and Rp is not None:
                cv2.line(vis, Lp, Rp, _BARBELL_BAR_COLOR, 3)
            if Lp is not None:
                r = 8 if L_vis else 4
                cv2.circle(vis, Lp, r, _BARBELL_L_COLOR, -1)
                cv2.circle(vis, Lp, r + 1, (0, 0, 0), 1)
            if Rp is not None:
                r = 8 if R_vis else 4
                cv2.circle(vis, Rp, r, _BARBELL_R_COLOR, -1)
                cv2.circle(vis, Rp, r + 1, (0, 0, 0), 1)

        writer.write(vis)
        frame_idx += 1

    cap.release()
    writer.release()
    _transcode_to_h264(Path(output_path))


@dataclass
class SkeletonArtifacts:
    keypoints_2d_path: Path
    keypoints_3d_path: Path
    keypoints_3d_refined_path: Path
    skeleton_stgcn_path: Path
    skeleton_csv_path: Path


ProgressFn = Optional[Callable[[str, float], None]]


def extract_skeleton(
    video_path: Path,
    output_dir: Path,
    device: str = "cuda",
    progress: ProgressFn = None,
    frames=None,
    fps=None,
    stride: int = 1,
) -> SkeletonArtifacts:
    """NLF single-forward skeleton extraction (replaces v7 Step1->4).

    Produces the same artifacts/formats the downstream (barbell merge, overlay,
    GCN) expects: COCO-17 2D, H36M-17 3D, root-relative-meter ST-GCN tensor.
    """
    import numpy as np

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(video_path)
    stem = video_path.stem

    artifacts = SkeletonArtifacts(
        keypoints_2d_path=output_dir / f"keypoints_2d_{stem}.npy",
        keypoints_3d_path=output_dir / f"keypoints_3d_{stem}.npy",
        keypoints_3d_refined_path=output_dir / f"keypoints_3d_refined_{stem}.npy",
        skeleton_stgcn_path=output_dir / f"skeleton_stgcn_{stem}.npy",
        skeleton_csv_path=output_dir / f"skeleton_{stem}.csv",
    )

    def _report(stage: str, frac: float) -> None:
        if progress is not None:
            progress(stage, frac)

    _report("NLF 로딩 (single-forward 2D+3D)", 0.0)
    model, weights = _load_nlf(device)

    if frames is None:
        frames, fps = read_frames(video_path)
    _report("NLF 추론 (frame batch)", 0.15)

    def _nlf_prog(f):
        _report(f"NLF 자세 추론 {int(f * 100)}%", 0.15 + 0.75 * f)
    kp2d_coco, kp3d_h36m, T, n_no_det = _run_nlf(model, weights, frames, device,
                                                  stride=stride, progress=_nlf_prog)

    _report("ST-GCN 포맷 변환 / 저장", 0.9)
    np.save(artifacts.keypoints_2d_path, kp2d_coco)                  # (T,17,3) COCO
    np.save(artifacts.keypoints_3d_path, kp3d_h36m)                  # (T,17,3) H36M mm
    np.save(artifacts.keypoints_3d_refined_path, kp3d_h36m)          # NLF = "refined" (no SynSP)
    np.save(artifacts.skeleton_stgcn_path, _to_stgcn_format_meters(kp3d_h36m))

    # lightweight CSV (frame, joint, x, y, z meters) — not consumed downstream
    rel_m = (kp3d_h36m - kp3d_h36m[:, 0:1, :]) / _UNIT_MM
    with open(artifacts.skeleton_csv_path, "w", encoding="utf-8") as f:
        f.write("frame,joint,x,y,z\n")
        for t in range(T):
            for j in range(17):
                x, y, z = rel_m[t, j]
                f.write(f"{t},{j},{x:.5f},{y:.5f},{z:.5f}\n")

    _report(f"Skeleton 추출 완료 (T={T}, no_det={n_no_det})", 1.0)
    return artifacts
