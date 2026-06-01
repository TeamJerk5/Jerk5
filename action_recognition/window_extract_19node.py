"""
window_extract_19node.py — 19노드 skeleton npy → SSL window corpus.

기존 17노드 window_extract.py (code/gcn/ssl/scripts/window_extract.py)와 동일 로직.
V dimension 19로 일반화 (V=17 입력도 지원).

input:  day5_v5/skeleton_19node/skeleton_stgcn_*.npy   (1, 3, T, 19, 1)
output: code-stgcnpp-19node-wt/ssl/corpus/datav8_windows.npz   shape (N, 100, 19, 3)
        + datav8_windows_meta.json, corpus_stats.json

merge_19node.py 실행 후에 돌려야 함.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path(r"C:\Users\<user>\HSB\Jerk5\day5_v5\skeleton_19node")
DEFAULT_OUT_DIR = Path(r"C:\Users\<user>\HSB\Jerk5\code-stgcnpp-19node-wt\ssl\corpus")
WINDOW = 100      # frame 길이 (1.67s @ 60fps)
STRIDE = 32       # 50% overlap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR),
                    help="skeleton_19node npy 디렉토리 (default: v7 day5_v5)")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--prefix", type=str, default="datav8",
                    help="출력 파일 prefix. NLF는 'nlf' → nlf_windows.npz (v7 corpus 보존)")
    args = ap.parse_args()
    DATA_DIR = Path(args.data_dir)
    OUT_DIR = Path(args.out_dir)
    prefix = args.prefix

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA_DIR.glob("skeleton_stgcn_*.npy"))
    print(f"[window_extract] found {len(files)} skeleton files in {DATA_DIR}")
    print(f"[window_extract] window={WINDOW} stride={STRIDE}")
    if not files:
        print("[error] no input files — merge_19node.py 먼저 실행하세요")
        return 1

    all_windows = []
    all_meta = []
    skipped_short = 0
    skipped_nan = 0
    T_per_clip = []
    V_seen = set()

    for clip_idx, f in enumerate(files):
        arr = np.load(f)
        if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[4] != 1:
            print(f"  skip (unexpected shape): {f.name} {arr.shape}")
            continue
        V = arr.shape[3]
        V_seen.add(V)
        arr = arr[0, :, :, :, 0]                          # (3, T, V)
        arr = arr.transpose(1, 2, 0).astype(np.float32)   # (T, V, 3)
        T = arr.shape[0]
        T_per_clip.append(T)

        if T < WINDOW:
            skipped_short += 1
            continue

        for start in range(0, T - WINDOW + 1, STRIDE):
            w = arr[start:start + WINDOW]                  # (WINDOW, V, 3)
            if not np.isfinite(w).all():
                skipped_nan += 1
                continue
            all_windows.append(w)
            all_meta.append({
                "clip_idx": clip_idx,
                "file": f.name,
                "start": int(start),
            })

    if len(V_seen) != 1:
        print(f"[warn] mixed V across clips: {V_seen}")
    windows = np.stack(all_windows, axis=0)
    print(f"[window_extract] total windows: {windows.shape}")
    print(f"[window_extract] skipped (T<window): {skipped_short}, skipped (NaN/Inf): {skipped_nan}")

    out_npz = OUT_DIR / f"{prefix}_windows.npz"
    np.savez_compressed(out_npz, windows=windows)
    print(f"[window_extract] saved: {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)")

    meta_path = OUT_DIR / f"{prefix}_windows_meta.json"
    with meta_path.open("w", encoding="utf-8") as fp:
        json.dump(all_meta, fp)
    print(f"[window_extract] saved: {meta_path}")

    stats = {
        "n_source_clips": len(files),
        "n_clips_skipped_too_short": skipped_short,
        "n_windows_skipped_nan": skipped_nan,
        "n_windows": len(all_windows),
        "window_size": WINDOW,
        "stride": STRIDE,
        "windows_shape": list(windows.shape),
        "source_T_stats": {
            "mean": float(np.mean(T_per_clip)),
            "median": float(np.median(T_per_clip)),
            "min": int(min(T_per_clip)),
            "max": int(max(T_per_clip)),
        },
        "data_dir": str(DATA_DIR),
        "V_observed": sorted(V_seen),
    }
    stats_path = OUT_DIR / f"{prefix}_corpus_stats.json"
    with stats_path.open("w", encoding="utf-8") as fp:
        json.dump(stats, fp, indent=2)
    print(f"[window_extract] saved: {stats_path}")
    print("\n=== stats ===")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
