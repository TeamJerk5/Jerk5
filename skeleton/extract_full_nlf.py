"""Full 1844-clip NLF skeleton extraction — single forward outputs 2D + 3D.

Output layout (default: C:/Users/<user>/HSB/Jerk5/day5_v5_nlf/):
    skeleton_stgcn/skeleton_stgcn_{clip_key}.npy   (1, 3, T, 17, 1) root-rel METERS
    keypoints_2d/keypoints_2d_{clip_key}.npy       (T, 17, 3) pixel xy + conf
    keypoints_3d_raw/keypoints_3d_raw_{clip_key}.npy (T, 17, 3) raw camera-space mm
    extraction_log.json — per-clip: T, n_no_det, elapsed_s

NLF native output scale = mm (verified empirically: shoulder-to-hip ~ 464 mm).
to_stgcn_format() divides by 1000 to produce METERS, root-relative — consistent
with v7's skeleton_stgcn convention.

Resumable: skips clips whose skeleton_stgcn output already exists.

Run:
    python extract_full_nlf.py [--out_dir DIR] [--limit N] [--keys k1,k2]
"""
import os
import sys
import time
import glob
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import torch
import torchvision  # noqa

from config import (
    NLF_CHECKPOINT, NLF_SKELETON, NLF_DEFAULT_FOV_DEGREES,
    NLF_DETECTOR_THRESHOLD, NLF_INTERNAL_BATCH_SIZE, NLF_FRAME_BATCH,
)

DEFAULT_RAW_DIR = r"C:/Users/<user>/HSB/Jerk5/day5_v5/raw_clips"
DEFAULT_OUT_DIR = r"C:/Users/<user>/HSB/Jerk5/day5_v5_nlf"

# NLF empirically outputs camera-space mm.
NLF_OUTPUT_UNIT_MM = 1000.0


def load_nlf(device):
    print(f"[load] NLF: {os.path.basename(NLF_CHECKPOINT)}", flush=True)
    m = torch.jit.load(NLF_CHECKPOINT, map_location=device).eval()
    inds = m.per_skeleton_indices[NLF_SKELETON]
    cano = m.crop_model.canonical_locs()[inds]
    weights = m.get_weights_for_canonical_points(cano)
    return m, weights


def process_one(model, weights, video_path, device,
                batch=NLF_FRAME_BATCH, num_aug=1):
    """Return (kp2d, kp3d_mm, T, n_no_det). kp3d_mm in raw camera-space mm."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    T = len(frames)
    kp2d = np.zeros((T, 17, 3), dtype=np.float32)
    kp3d = np.zeros((T, 17, 3), dtype=np.float32)
    last_kp2d = last_kp3d = None
    n_no_det = 0
    for s in range(0, T, batch):
        e = min(s + batch, T)
        bt = (torch.from_numpy(np.stack(frames[s:e], 0))
              .permute(0, 3, 1, 2).contiguous().to(device))
        with torch.inference_mode():
            pred = model.detect_poses_batched(
                bt, weights=weights,
                default_fov_degrees=NLF_DEFAULT_FOV_DEGREES,
                num_aug=num_aug,
                detector_threshold=NLF_DETECTOR_THRESHOLD,
                internal_batch_size=NLF_INTERNAL_BATCH_SIZE,
            )
        for i in range(e - s):
            boxes = pred['boxes'][i].detach().cpu().numpy()
            if len(boxes) == 0:
                n_no_det += 1
                if last_kp2d is not None:
                    kp2d[s + i] = last_kp2d
                    kp3d[s + i] = last_kp3d
                continue
            poses2d = pred['poses2d'][i].detach().cpu().numpy()
            poses3d = pred['poses3d'][i].detach().cpu().numpy()
            uncerts = pred['uncertainties'][i].detach().cpu().numpy()
            areas = boxes[:, 2] * boxes[:, 3]
            mi = int(np.argmax(areas))
            kp2d[s + i, :, :2] = poses2d[mi]
            kp2d[s + i, :, 2] = np.exp(-uncerts[mi])
            kp3d[s + i] = poses3d[mi]
            last_kp2d = kp2d[s + i].copy()
            last_kp3d = kp3d[s + i].copy()
        del bt, pred
    torch.cuda.synchronize()
    return kp2d, kp3d, T, n_no_det


def to_stgcn_format_meters(kp3d_mm):
    """NLF raw mm → root-relative meters → (1, 3, T, 17, 1) STGCN format.
    Matches v7 scale convention (~[-0.5, 0.5] m typical body extent).
    """
    pelv = kp3d_mm[:, 0:1, :]            # (T, 1, 3)
    rel_mm = kp3d_mm - pelv               # (T, 17, 3) mm
    rel_m = rel_mm / NLF_OUTPUT_UNIT_MM   # (T, 17, 3) meters
    out = rel_m.transpose(2, 0, 1)[:, :, :, None]  # (3, T, 17, 1)
    return out[None].astype(np.float32)            # (1, 3, T, 17, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default=DEFAULT_RAW_DIR,
                        help="Directory containing KNSF_*.mp4")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                        help="Output root dir for NLF extraction")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N clips (debug)")
    parser.add_argument("--keys", type=str, default=None,
                        help="Comma-separated clip keys to extract")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract even if skeleton_stgcn exists")
    args = parser.parse_args()

    out_dir = args.out_dir
    for sub in ("keypoints_2d", "keypoints_3d_raw", "skeleton_stgcn"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    log_path = os.path.join(out_dir, "extraction_log.json")

    all_videos = sorted(glob.glob(os.path.join(args.raw_dir, "*.mp4")))
    print(f"[init] found {len(all_videos)} mp4 in {args.raw_dir}", flush=True)

    if args.keys:
        wanted = set(k.strip() for k in args.keys.split(","))
        all_videos = [v for v in all_videos
                      if os.path.splitext(os.path.basename(v))[0] in wanted]
        print(f"[init] filtered by --keys: {len(all_videos)} clips", flush=True)
    if args.limit:
        all_videos = all_videos[: args.limit]
        print(f"[init] limited to first {len(all_videos)} clips", flush=True)

    # resumability: skip clips whose skeleton_stgcn already exists
    todo = []
    skipped = 0
    for v in all_videos:
        key = os.path.splitext(os.path.basename(v))[0]
        stgcn_path = os.path.join(out_dir, "skeleton_stgcn",
                                  f"skeleton_stgcn_{key}.npy")
        if os.path.exists(stgcn_path) and not args.overwrite:
            skipped += 1
            continue
        todo.append(v)
    print(f"[init] todo={len(todo)}  skipped={skipped}", flush=True)
    if not todo:
        print("[init] nothing to do, exiting.", flush=True)
        return

    device = "cuda"
    t_load = time.time()
    model, weights = load_nlf(device)
    print(f"[load] model loaded in {time.time()-t_load:.1f}s", flush=True)

    # load existing log if resuming
    log = {"clips": {}, "started_at": None, "completed_at": None}
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                log = json.load(f)
        except Exception:
            pass
    log["started_at"] = log.get("started_at") or time.strftime("%Y-%m-%d %H:%M:%S")

    t_all = time.time()
    n_ok = n_err = 0
    for i, v in enumerate(todo, 1):
        key = os.path.splitext(os.path.basename(v))[0]
        t0 = time.time()
        try:
            kp2d, kp3d_mm, T, n_nd = process_one(model, weights, v, device)
            np.save(os.path.join(out_dir, "keypoints_2d",
                                 f"keypoints_2d_{key}.npy"), kp2d)
            np.save(os.path.join(out_dir, "keypoints_3d_raw",
                                 f"keypoints_3d_raw_{key}.npy"), kp3d_mm)
            stgcn = to_stgcn_format_meters(kp3d_mm)
            np.save(os.path.join(out_dir, "skeleton_stgcn",
                                 f"skeleton_stgcn_{key}.npy"), stgcn)
            elapsed = time.time() - t0
            log["clips"][key] = {
                "T": int(T), "n_no_det": int(n_nd),
                "elapsed_s": round(elapsed, 2),
                "ms_per_frame": round(elapsed / max(T, 1) * 1000, 2),
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            n_ok += 1
            if i <= 4 or i % 10 == 0 or i == len(todo):
                avg = (time.time() - t_all) / i
                eta = avg * (len(todo) - i) / 3600
                print(f"  [{i:4d}/{len(todo)}] {key}: T={T} took={elapsed:.1f}s "
                      f"({elapsed/max(T,1)*1000:.1f}ms/f) no_det={n_nd}  "
                      f"ETA={eta:.2f}h", flush=True)
            if i % 50 == 0 or i == len(todo):
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(log, f, indent=2)
        except Exception as e:
            n_err += 1
            log["clips"][key] = {"error": repr(e),
                                 "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            print(f"  [{i:4d}/{len(todo)}] {key}: ERROR {e!r}", flush=True)

    total_s = time.time() - t_all
    log["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"\n[done] processed={n_ok} errored={n_err} skipped={skipped} "
          f"in {total_s:.0f}s ({total_s/3600:.2f}h)", flush=True)
    print(f"[log] {log_path}", flush=True)


if __name__ == "__main__":
    main()
