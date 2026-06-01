"""Merge skeleton + barbell into a 19-node ST-GCN npy.

Uses ``merge_19node/barbell_alignment.py`` for the
pixel-to-meter alignment (per-clip median shoulder-distance scale, L/R
swap from camera POV to subject POV, etc.).

Input:
  - skeleton_stgcn_path: (1, 3, T, 17, 1) float32, H3.6M, root-relative meters
  - keypoints_2d_path: (T, 17, 3), COCO 17, image pixels + confidence
  - barbell_csv_path: CSV with columns [frame_idx, side, x, y, visible]
    side ∈ {'L','R'} in **camera POV** (load_barbell_csv swaps to subject POV)

Output:
  - npy file at output_path, shape (1, 3, T, 19, 1), float32
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from configs.paths import add_gcn_paths_to_sys


def merge_to_19node(
    skeleton_stgcn_path: Path,
    keypoints_2d_path: Path,
    barbell_csv_path: Path,
    output_path: Path,
) -> Path:
    add_gcn_paths_to_sys()
    from barbell_alignment import (
        compute_barbell_3d,
        load_barbell_csv,
        merge_skeleton_barbell,
    )

    skeleton_stgcn_path = Path(skeleton_stgcn_path)
    keypoints_2d_path = Path(keypoints_2d_path)
    barbell_csv_path = Path(barbell_csv_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    skel = np.load(skeleton_stgcn_path)
    if not (skel.shape[0] == 1 and skel.shape[1] == 3
            and skel.shape[3] == 17 and skel.shape[4] == 1):
        raise ValueError(f"unexpected skeleton shape: {skel.shape}")
    skel_3d = skel[0]                                      # (3, T, 17, 1)

    pose_2d = np.load(keypoints_2d_path)                   # (T, 17, 3) COCO
    barbell_raw, _ = load_barbell_csv(str(barbell_csv_path))  # (T, 2, 3)

    T = min(skel_3d.shape[1], pose_2d.shape[0], barbell_raw.shape[0])
    skel_3d = skel_3d[:, :T]
    pose_2d = pose_2d[:T]
    barbell_xy = barbell_raw[:T, :, :2].copy()

    barbell_3d, _ = compute_barbell_3d(skel_3d, pose_2d, barbell_xy)
    merged = merge_skeleton_barbell(skel_3d, barbell_3d)   # (3, T, 19, 1)
    out = merged[None].astype(np.float32)                  # (1, 3, T, 19, 1)
    np.save(output_path, out)
    return output_path
