"""
barbell_alignment.py — barbell 2D pixel → root-relative meters 변환.

전제:
  - skeleton: npy (1, 3, T, 17, 1), root-relative meters, H3.6M 17-joint
    (v7: MotionAGFormer-S / NLF: NLF native, mm→m)
  - barbell CSV: columns [frame_idx, side, x, y, visible], side ∈ {'L','R'}, image pixel
  - 2D pose: npy (T, 17, 3) = (x, y, conf), image pixel
    joint layout 은 pose_format 으로 분기:
      "coco": v7 step1 출력 (ViTPose-B + RTMDet-nano)
      "h36m": NLF native 출력 (단일 forward 2D+3D)

전략:
  shoulder distance 를 scale anchor 로 쓰되 per-clip median 으로 고정한다 (2026-05-26):
      scale = median_t( shoulder_dist_meters / shoulder_dist_pixels )   (clip 단위 상수, isotropic)
      barbell_meter_xy = wrist_meter_xy + (barbell_pixel - wrist_pixel) * scale
      barbell_meter_z  = wrist_meter_z   (그립 가정)
  per-frame scale 은 선수가 측면 회전 시 shoulder px 거리가 급감해 폭주하므로 median 으로 고정.

좌표계 convention:
  - image 2D:    y-down (origin = top-left)
  - skeleton 3D: v7/NLF 출력 모두 y-down 으로 검증됨 (2026-05-28) → image 와 동일
  → y 부호 반전 불필요 (Y_FLIP=False).
"""
import os

import numpy as np
import pandas as pd

# 19노드 그래프에서 barbell 이 차지하는 노드 인덱스
BARBELL_L = 17
BARBELL_R = 18

# 3D skeleton anchor 인덱스 — 입력 skeleton 은 항상 H3.6M 17-joint
H36M_L_WRIST = 13
H36M_R_WRIST = 16
H36M_L_SHOULDER = 11
H36M_R_SHOULDER = 14

# 2D pose anchor 인덱스 — pose_format(2D layout)에 따라 분기
POSE_2D_INDICES = {
    "coco": {"l_wrist": 9, "r_wrist": 10, "l_shoulder": 5, "r_shoulder": 6},
    "h36m": {"l_wrist": 13, "r_wrist": 16, "l_shoulder": 11, "r_shoulder": 14},
}

# image(y-down) → skeleton(y-up) 변환 시 y 부호 반전 여부.
# 2026-05-28: v7/NLF skeleton 모두 y-down 으로 검증 (KNSF_day1_001: head_y<root_y<foot_y) → 반전 불필요.
Y_FLIP = False


def load_barbell_csv(csv_path):
    """barbell CSV → (out, T).

    out: (T, 2, 3) float32 — idx 0 = subject L (~L_wrist), idx 1 = subject R (~R_wrist),
         channel = (x_px, y_px, visible).

    side swap: CSV 의 'L'/'R' 은 **카메라 POV**(cotracker convention)지만 skeleton joint 는
    **subject POV** 라 좌우가 거울상이다. 따라서 CSV 'L' → subject R(idx 1), 'R' → subject L(idx 0).
    (KNSF_day1_001 frame 0 에서 검증, 2026-05-23)
    """
    df = pd.read_csv(csv_path)
    T = int(df["frame_idx"].max()) + 1
    out = np.zeros((T, 2, 3), dtype=np.float32)

    frame = df["frame_idx"].to_numpy(dtype=int)
    side = np.where(df["side"].to_numpy() == "L", 1, 0)  # camera→subject swap
    out[frame, side, 0] = df["x"].to_numpy()
    out[frame, side, 1] = df["y"].to_numpy()
    out[frame, side, 2] = df["visible"].to_numpy()
    return out, T


def compute_barbell_3d(skeleton_3d, pose_2d, barbell_xy, pose_format="coco"):
    """barbell 2D pixel → barbell 3D root-relative meters.

    Args:
        skeleton_3d: (3, T, 17, 1) root-relative meters (H3.6M).
        pose_2d: (T, 17, 3) image pixel + conf. joint layout 은 pose_format 에 따름.
        barbell_xy: (T, 2, 2) barbell pixel (subject L, R).
        pose_format: "coco" (wrist 9/10, shoulder 5/6) | "h36m" (wrist 13/16, shoulder 11/14).

    Returns:
        barbell_3d: (3, T, 2, 1) root-relative meters (L, R).
        scale: (T,) meters-per-pixel (clip 상수, 디버그용).
    """
    if pose_format not in POSE_2D_INDICES:
        raise ValueError(f"unknown pose_format: {pose_format!r}, expected 'coco' or 'h36m'")
    idx = POSE_2D_INDICES[pose_format]
    T = skeleton_3d.shape[1]

    # 3D anchors (meters) — 항상 H3.6M
    wrist_L_m = skeleton_3d[:, :, H36M_L_WRIST, 0]            # (3, T)
    wrist_R_m = skeleton_3d[:, :, H36M_R_WRIST, 0]
    sho_L_m = skeleton_3d[:, :, H36M_L_SHOULDER, 0]
    sho_R_m = skeleton_3d[:, :, H36M_R_SHOULDER, 0]
    shoulder_dist_m = np.linalg.norm(sho_L_m - sho_R_m, axis=0)     # (T,)

    # 2D anchors (pixels) — layout 은 pose_format 에 따라
    wrist_L_px = pose_2d[:, idx["l_wrist"], :2]              # (T, 2)
    wrist_R_px = pose_2d[:, idx["r_wrist"], :2]
    sho_L_px = pose_2d[:, idx["l_shoulder"], :2]
    sho_R_px = pose_2d[:, idx["r_shoulder"], :2]
    shoulder_dist_px = np.linalg.norm(sho_L_px - sho_R_px, axis=1)  # (T,)

    # per-clip median scale (2026-05-26). 고정 카메라 + 해부학적 shoulder length 일정.
    # per-frame scale 은 측면 회전 시 shoulder px dist 급감 → scale 폭발(±5m) 하므로 median 으로 고정.
    eps = 1e-3
    valid = shoulder_dist_px > eps
    if int(valid.sum()) >= 5:
        scale_const = float(np.median(shoulder_dist_m[valid] / shoulder_dist_px[valid]))
    else:
        scale_const = 0.0  # valid frame 부족 → div-by-zero 회피
    scale = np.full(T, scale_const, dtype=np.float32)

    # pixel delta (barbell - wrist) → meters
    delta_L_m = (barbell_xy[:, 0, :] - wrist_L_px) * scale[:, None]    # (T, 2)
    delta_R_m = (barbell_xy[:, 1, :] - wrist_R_px) * scale[:, None]
    if Y_FLIP:
        delta_L_m[:, 1] *= -1
        delta_R_m[:, 1] *= -1

    barbell_L_3d = np.zeros((3, T), dtype=np.float32)
    barbell_R_3d = np.zeros((3, T), dtype=np.float32)
    barbell_L_3d[0] = wrist_L_m[0] + delta_L_m[:, 0]    # x
    barbell_L_3d[1] = wrist_L_m[1] + delta_L_m[:, 1]    # y
    barbell_L_3d[2] = wrist_L_m[2]                       # z = wrist z (그립 가정)
    barbell_R_3d[0] = wrist_R_m[0] + delta_R_m[:, 0]
    barbell_R_3d[1] = wrist_R_m[1] + delta_R_m[:, 1]
    barbell_R_3d[2] = wrist_R_m[2]

    out = np.stack([barbell_L_3d, barbell_R_3d], axis=2)[:, :, :, None]   # (3, T, 2, 1)
    return out, scale


def merge_skeleton_barbell(skeleton_3d, barbell_3d):
    """skeleton (3,T,17,1) + barbell (3,T,2,1) → (3, T, 19, 1).

    노드 순서 (변경 금지): [skel 0..16, BARBELL_L=17, BARBELL_R=18].
    """
    assert skeleton_3d.shape[2] == 17 and skeleton_3d.shape[3] == 1
    assert barbell_3d.shape[2] == 2 and barbell_3d.shape[3] == 1
    return np.concatenate([skeleton_3d, barbell_3d], axis=2)


def extract_clip_key(filename):
    """파일명에서 `KNSF_day{N}_{NUM}` clip key 추출.

    skeleton: skeleton_stgcn_{ID}_KNSF_day{N}_{NUM}.npy
    barbell:  cotracker_KNSF_day{N}_{NUM}.csv
    pose_2d:  keypoints_2d_KNSF_day{N}_{NUM}.npy
    """
    name = os.path.splitext(os.path.basename(filename))[0]
    idx = name.find("KNSF_day")
    if idx < 0:
        raise ValueError(f"no KNSF_day pattern in {filename!r}")
    return name[idx:]
