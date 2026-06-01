"""Barbell extraction wrapper.

Runs the TeamJerk5/barbell pipeline (YOLO + motion-darkening + CoTracker3) on a
video as a subprocess (``barbell/run_pipeline.py``) so the upstream code stays
untouched, then copies the resulting per-clip cotracker CSV to a stable path.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from configs.paths import BARBELL_REPO_DIR, BARBELL_MODEL_PATH

# 업로드 클립 stem 이 KNSF_dayN_NNN 이면 그 키를, 아니면 stem 을 clip 이름으로 쓴다.
CLIP_KEY_PATTERN = re.compile(r"KNSF_day\d+_\d+")


def _derive_clip_name(video_path: Path) -> str:
    m = CLIP_KEY_PATTERN.search(video_path.stem)
    return m.group(0) if m else video_path.stem


def _find_cotracker_csv(work_dir: Path, clip: str) -> Optional[Path]:
    # repo README 의 표준 출력은 cotracker_<clip>.csv.
    for c in (work_dir / clip / f"cotracker_{clip}.csv",
              work_dir / f"cotracker_{clip}.csv"):
        if c.exists():
            return c
    sub = work_dir / clip
    for found in (sub.glob("cotracker_*.csv") if sub.exists() else []):
        return found
    return None


def extract_via_yolo(
    video_path: Path,
    output_csv_path: Path,
    work_dir: Path,
) -> Path:
    """Run barbell/run_pipeline.py and copy the cotracker CSV out."""
    if not BARBELL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Barbell model not found: {BARBELL_MODEL_PATH}. Download from\n"
            f"https://drive.google.com/file/d/1P1TfvX5zjHwE97-fRkn2zITloppjbkl7/view"
        )

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(video_path).resolve()
    clip = _derive_clip_name(video_path)

    cmd = [
        sys.executable,
        str(BARBELL_REPO_DIR / "run_pipeline.py"),
        str(video_path),
        "--out", str(work_dir),
        "--clip", clip,
    ]
    env = os.environ.copy()
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    # CoTracker3 입력 해상도를 768 -> 512 로 줄여 ~1.8x 속도. 정확도 영향 미미.
    env.setdefault("COTRACKER_MAX_SIDE", "512")

    result = subprocess.run(
        cmd, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Barbell pipeline failed (exit "
            f"{result.returncode}).\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )

    csv_src = _find_cotracker_csv(work_dir, clip)
    if csv_src is None:
        raise FileNotFoundError(
            f"No cotracker CSV produced under {work_dir}.\n"
            f"STDOUT:\n{result.stdout[-2000:]}\n"
            f"STDERR:\n{result.stderr[-2000:]}"
        )
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(csv_src, output_csv_path)
    return output_csv_path


def get_barbell_csv(
    video_path: Path,
    output_csv_path: Path,
    extract_work_dir: Optional[Path] = None,
) -> Path:
    """Extract a barbell CSV for the given video via the TeamJerk5/barbell pipeline.

    Args:
        video_path: input clip
        output_csv_path: final CSV location (downstream code uses only this path)
        extract_work_dir: scratch dir for the subprocess (default: next to output)
    """
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    if extract_work_dir is None:
        extract_work_dir = output_csv_path.parent / "barbell_work"
    return extract_via_yolo(Path(video_path), output_csv_path, extract_work_dir)
