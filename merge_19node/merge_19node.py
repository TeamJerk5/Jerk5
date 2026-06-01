"""
merge_19node.py — 17노드 skeleton + barbell → 19노드 skeleton npy 저장 (pre-compute).

입력:
    skeleton: {skel_dir}/skeleton_stgcn_*KNSF_day{N}_{NUM}.npy   (1, 3, T, 17, 1)
              root-relative meters, H3.6M 17-joint
    barbell : {barbell_dir}/cotracker_KNSF_day{N}_{NUM}.csv
    pose_2d : {pose_dir}/keypoints_2d_KNSF_day{N}_{NUM}.npy       (T, 17, 3)

출력:
    {out_dir}/skeleton_stgcn_*KNSF_day{N}_{NUM}.npy               (1, 3, T, 19, 1)

지원 파이프라인 (--pose-format 으로 분기):
    v7  : skel = day5_v5 (MotionAGFormer-S 3D),     pose = day5_v5 (COCO 2D)
    NLF : skel = day5_v5_nlf (NLF 3D → m, root-rel), pose = day5_v5_nlf (H36M 2D)

사용 예:
    python merge_19node.py --pose-format h36m \
        --skel-dir .../skeleton_stgcn --pose-dir .../keypoints_2d --out-dir .../skeleton_19node
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barbell_alignment import (
    compute_barbell_3d,
    extract_clip_key,
    load_barbell_csv,
    merge_skeleton_barbell,
)

DEFAULT_SKEL_DIR = r"C:\Users\<user>\HSB\Jerk5\day5_v5"
DEFAULT_BARBELL_DIR = r"C:\Users\<user>\HSB\Jerk5\day5_v5\barbell_csv"
DEFAULT_POSE2D_DIR = r"C:\Users\<user>\HSB\Jerk5\day5_v5\keypoints_2d"
DEFAULT_OUT_DIR = r"C:\Users\<user>\HSB\Jerk5\day5_v5\skeleton_19node"


def parse_args():
    p = argparse.ArgumentParser(description="17-node skeleton + barbell → 19-node npy")
    p.add_argument("--skel-dir", default=DEFAULT_SKEL_DIR,
                   help="skeleton_stgcn_*.npy (17-joint) 디렉토리")
    p.add_argument("--barbell-dir", default=DEFAULT_BARBELL_DIR, help="cotracker_*.csv 디렉토리")
    p.add_argument("--pose-dir", default=DEFAULT_POSE2D_DIR, help="keypoints_2d_*.npy 디렉토리")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="19-node npy 출력 디렉토리")
    p.add_argument("--pose-format", choices=["coco", "h36m"], default="h36m",
                   help="2D pose layout: 'h36m'(NLF, default) | 'coco'(v7 레거시)")
    p.add_argument("--limit", type=int, default=None, help="첫 N개 clip 만 처리 (디버그)")
    p.add_argument("--keys", type=str, default=None,
                   help="처리할 clip key 콤마 구분 (예: KNSF_day1_001,KNSF_day3_050)")
    p.add_argument("--overwrite", action="store_true", help="기존 출력도 덮어쓰기")
    return p.parse_args()


def index_by_clip_key(directory, pattern):
    """{clip_key: filepath} for files matching pattern. returns (index, n_files)."""
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    return {extract_clip_key(f): f for f in files}, len(files)


def select_clip_keys(skel_idx, csv_idx, pose_idx, keys=None, limit=None):
    """세 소스에 공통으로 존재하는 clip key 목록 (+ 누락/필터 로깅)."""
    common = sorted(set(skel_idx) & set(csv_idx) & set(pose_idx))
    missing_pose = set(skel_idx) - set(pose_idx)
    print(f"[init] common: {len(common)}  missing csv: {len(set(skel_idx) - set(csv_idx))}  "
          f"missing pose: {len(missing_pose)}", flush=True)
    if missing_pose:
        print(f"[init] sample missing pose keys: {sorted(missing_pose)[:5]}", flush=True)

    if keys:
        wanted = {k.strip() for k in keys.split(",")}
        common = [k for k in common if k in wanted]
        print(f"[init] filtered by --keys: {len(common)} clips", flush=True)
    if limit:
        common = common[:limit]
        print(f"[init] limited to first {len(common)} clips", flush=True)
    return common


def merge_clip(skel_path, csv_path, pose_path, pose_format):
    """한 clip 의 skeleton+barbell → (1,3,T,19,1) float32. returns (out, warning_or_None)."""
    skel = np.load(skel_path)
    assert (skel.shape[0] == 1 and skel.shape[1] == 3
            and skel.shape[3] == 17 and skel.shape[4] == 1), skel.shape
    pose_2d = np.load(pose_path)
    barbell_raw, T_csv = load_barbell_csv(csv_path)

    T_skel, T_pose = skel.shape[2], pose_2d.shape[0]
    T = min(T_skel, T_pose, T_csv)
    warning = None
    if not (T_skel == T_pose == T_csv):
        warning = f"T mismatch skel={T_skel} pose={T_pose} csv={T_csv}, truncated to {T}"

    skel_3d = skel[0][:, :T]
    pose_2d = pose_2d[:T]
    # 2026-05-23: visible 무시, CSV raw xy 그대로 사용
    barbell_xy = barbell_raw[:T, :, :2].copy()

    barbell_3d, _ = compute_barbell_3d(skel_3d, pose_2d, barbell_xy, pose_format=pose_format)
    merged = merge_skeleton_barbell(skel_3d, barbell_3d)          # (3, T, 19, 1)
    return merged[None].astype(np.float32), warning              # (1, 3, T, 19, 1)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    skel_idx, n_skel = index_by_clip_key(args.skel_dir, "skeleton_stgcn_*.npy")
    csv_idx, n_csv = index_by_clip_key(args.barbell_dir, "*.csv")
    pose_idx, n_pose = index_by_clip_key(args.pose_dir, "*.npy")
    print(f"[init] skel={n_skel} csv={n_csv} pose2d={n_pose}  pose_format={args.pose_format}",
          flush=True)

    keys = select_clip_keys(skel_idx, csv_idx, pose_idx, args.keys, args.limit)

    done = skip = err = 0
    warnings_list, errors = [], []
    for i, key in enumerate(keys, 1):
        skel_path = skel_idx[key]
        out_path = os.path.join(args.out_dir, os.path.basename(skel_path))
        if os.path.exists(out_path) and not args.overwrite:
            skip += 1
            continue
        try:
            out, warning = merge_clip(skel_path, csv_idx[key], pose_idx[key], args.pose_format)
            if warning:
                warnings_list.append((key, warning))
            np.save(out_path, out)
            done += 1
        except Exception as e:
            err += 1
            errors.append((key, repr(e)))

        if i % 100 == 0 or i == len(keys):
            print(f"[progress] {i}/{len(keys)}  done={done} skip={skip} err={err}", flush=True)

    print(f"\n[final] done={done} skip={skip} err={err}", flush=True)
    if warnings_list:
        print(f"[warnings] {len(warnings_list)}")
        for k, m in warnings_list[:20]:
            print(f"  {k}: {m}")
    if errors:
        print(f"[errors] {len(errors)}")
        for k, m in errors[:20]:
            print(f"  {k}: {m}")
    return 1 if err > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
