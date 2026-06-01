"""
pipeline/orchestrate.py — Jerk5 통합 오케스트레이션.

팀 UI 의 run_pipeline 계약(result dict + StageEvent progress)을
그대로 따르되, 내부 백엔드를 내 NLF single-forward 파이프라인으로 교체한다:

  decode   → 프레임 1회 디코딩 (skeleton + mesh 가 공유)
  skeleton → NLF single-forward (COCO-17 2D ⊕ H36M-17 3D)   [ViTPose+MAGFormer+SynSP 대체]
  barbell  → YOLO + CoTracker3 (../service/external/barbell)
  align    → barbell_alignment 로 17 + 2 = 19 node merge → (1,3,T,19,1)
  classify → STGCN++ 19node C=5(elbow-amplify) 5-fold soft-voting (NLF-trained a' ckpt)
  overlay  → skeleton + barbell overlay mp4
  mesh     → NLF SMPL-X verts → gsplat 정면+측면 홀로그램 dual_view.mp4 (비치명적)

반환 result dict 는 app.py / llm_analysis 가 그대로 소비한다. stage 이름은
app.py 의 _STAGE_RAIL / _STAGE_PROGRESS 키와 1:1 로 맞춰져 있다.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from pipeline.config import LIFT_CONFIG, STORAGE_DIR


@dataclass
class StageEvent:
    stage: str
    status: str            # 'start' | 'progress' | 'done' | 'error'
    message: str = ""
    progress: float = 0.0   # 0..1
    elapsed: float = 0.0


ProgressCallback = Optional[Callable[[StageEvent], None]]


def _emit(cb: ProgressCallback, ev: StageEvent) -> None:
    if cb is not None:
        cb(ev)


def run_pipeline(video_path: str,
                 lift_type: str,
                 metadata: Optional[Dict[str, Any]] = None,
                 job_id: Optional[str] = None,
                 progress_cb: ProgressCallback = None,
                 device: Optional[str] = None,
                 with_mesh: bool = True) -> Dict[str, Any]:
    """업로드 영상 → 판정 result dict (in-process; NLF 는 app.py prewarm 으로 상주)."""
    if lift_type not in LIFT_CONFIG:
        raise ValueError(f"unknown lift {lift_type!r}; valid: {list(LIFT_CONFIG)}")
    metadata = metadata or {}
    device = device or "cuda"
    if job_id is None:
        job_id = f"job_{int(time.time())}"

    work_dir = Path(STORAGE_DIR) / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(video_path)

    timings: Dict[str, float] = {}
    pipeline_start = time.time()

    def _start(stage: str, message: str, frac: float = 0.0) -> float:
        _emit(progress_cb, StageEvent(stage=stage, status="start",
                                      message=message, progress=frac))
        return time.time()

    def _done(stage: str, t0: float) -> None:
        el = time.time() - t0
        timings[stage] = el
        _emit(progress_cb, StageEvent(stage=stage, status="done",
                                      elapsed=el, progress=1.0))

    def _sub(stage: str, base: float, span: float):
        # 백엔드 step 의 0..1 진행을 StageEvent progress 로 중계 (rail 은 start/done
        # 만 보지만, 진행바 fallback + stdout 로그용으로 흘려보낸다).
        def _cb(s: str, f: float) -> None:
            _emit(progress_cb, StageEvent(stage=stage, status="progress",
                                          message=s, progress=base + span * f))
        return _cb

    # ── 0) decode (skeleton + mesh 공유 디코딩) ──
    from pipeline.skeleton import (
        read_frames, extract_skeleton, visualize_with_barbell,
    )
    t0 = _start("decode", "비디오 디코딩", 0.02)
    frames, fps = read_frames(video_path)
    if not frames:
        raise RuntimeError(f"failed to decode video: {video_path}")
    n_frames = len(frames)
    _done("decode", t0)

    # ── 1) skeleton (NLF single-forward 2D+3D) ──
    # prewarm 은 app.py 의 @st.cache_resource 가 부팅 시 1회 수행(in-process 상주).
    # 분석 루프 안에서 warmup 하면 매 분석 autotune 을 새로 태워 역효과라 하지 않는다.
    t0 = _start("skeleton", "스켈레톤 추출 (NLF single-forward 2D+3D)", 0.06)
    skel = extract_skeleton(video_path, work_dir, device=device,
                            frames=frames, fps=fps,
                            progress=_sub("skeleton", 0.06, 0.30))
    _done("skeleton", t0)

    # ── 2) barbell (YOLO + CoTracker3) ──
    from pipeline.barbell import get_barbell_csv
    t0 = _start("barbell", "바벨 추출 (YOLO + CoTracker3, 수 분 소요)", 0.40)
    barbell_csv = work_dir / "barbell.csv"
    get_barbell_csv(video_path, barbell_csv,
                    extract_work_dir=work_dir / "barbell_work")
    _done("barbell", t0)

    # ── 3) align (skeleton 17 + barbell 2 = 19 node) ──
    from pipeline.merge_19node import merge_to_19node
    t0 = _start("align", "좌표 정합 (19-node merge)", 0.72)
    sk19_path = work_dir / "skeleton_with_barbell.npy"     # llm_analysis 가 찾는 이름
    merge_to_19node(skel.skeleton_stgcn_path, skel.keypoints_2d_path,
                    barbell_csv, sk19_path)
    _done("align", t0)

    # ── 4) classify (STGCN++ 19node C=5 · 5-fold soft-voting) ──
    from pipeline.gcn_inference import run_inference
    t0 = _start("classify", "판정 (STGCN++ 19node C=5 · 5-fold)", 0.78)
    infer = run_inference(sk19_path, lift=lift_type, device=device)
    _done("classify", t0)

    verdict = {
        "verdict_idx": int(infer.predicted_class),         # 1=success, 0=fail
        "prob_success": float(infer.success_prob),
        "prob_fail": float(infer.fail_prob),
        "logits": None,                                     # softmax 앙상블만 (raw logit 미수집)
        "fold_probs": [[float(p) for p in row] for row in infer.fold_probs],
        "class_labels": list(infer.class_labels),
    }

    # ── 5) overlay (skeleton + barbell) ──
    t0 = _start("overlay", "오버레이 영상 생성", 0.86)
    overlay_path: Optional[Path] = work_dir / "overlay.mp4"
    try:
        visualize_with_barbell(video_path, skel.keypoints_2d_path,
                               skel.keypoints_3d_refined_path,
                               barbell_csv, overlay_path)
    except Exception as e:  # 비치명적: overlay 실패해도 판정은 유지
        _emit(progress_cb, StageEvent("overlay", "progress",
                                      f"overlay 실패(스킵): {e}", 0.88))
        overlay_path = None
    _done("overlay", t0)

    # ── 6) mesh (3D 홀로그램 dual-view; 비치명적). with_mesh=False 면 2단계(심화)로 미룬다 ──
    mesh_path: Optional[Path] = None
    if with_mesh:
        t0 = _start("mesh", "3D mesh 홀로그램 (NLF SMPL-X + gsplat)", 0.90)
        try:
            from pipeline.mesh_viewer import generate_mesh_viewer
            mesh_path = generate_mesh_viewer(video_path, work_dir, device=device,
                                             frames=frames, fps=fps,
                                             progress=_sub("mesh", 0.90, 0.09))
        except Exception as e:  # 비치명적: viewer 실패해도 판정은 유지
            _emit(progress_cb, StageEvent("mesh", "progress",
                                          f"mesh viewer 실패(스킵): {e}", 0.99))
        _done("mesh", t0)

    del frames  # 디코딩 프레임(수 GB) 해제
    total = time.time() - pipeline_start

    result: Dict[str, Any] = {
        "job_id": job_id,
        "video_path": video_path,
        "lift_type": lift_type,
        "lift_label": LIFT_CONFIG[lift_type]["label"],
        "metadata": metadata,
        "verdict": verdict,
        "n_frames": int(n_frames),
        "video_fps": float(fps),
        "timings": timings,
        "total_elapsed": total,
        "paths": {
            "keypoints_2d": str(skel.keypoints_2d_path),
            "keypoints_3d_refined": str(skel.keypoints_3d_refined_path),
            "skeleton_stgcn": str(skel.skeleton_stgcn_path),
            "barbell_csv": str(barbell_csv),
            "skeleton_with_barbell": str(sk19_path),
            "overlay_video": str(overlay_path) if overlay_path else "",
            "mesh_video": str(mesh_path) if mesh_path else "",
            "result_json": str(work_dir / "result.json"),
        },
    }

    with open(work_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    _emit(progress_cb, StageEvent("pipeline", "done",
                                  message=f"분석 완료 — 총 {total:.1f}초",
                                  elapsed=total, progress=1.0))
    return result


def generate_mesh_for_result(result: Dict[str, Any],
                             device: Optional[str] = None,
                             progress_cb: ProgressCallback = None) -> Dict[str, Any]:
    """판정 이후 2단계(심화) — mesh 홀로그램만 생성하고 result['paths']['mesh_video'] 갱신.
    영상은 video_path 로 재디코딩(frames=None). 비치명적: 실패 시 mesh_video 는 빈 문자열."""
    device = device or "cuda"
    work_dir = Path(STORAGE_DIR) / result["job_id"]
    video_path = result.get("video_path")
    mesh_video = ""

    def _mprog(s: str, f: float) -> None:
        _emit(progress_cb, StageEvent(stage="mesh", status="progress",
                                      message=s, progress=f))

    try:
        from pipeline.mesh_viewer import generate_mesh_viewer
        mp = generate_mesh_viewer(video_path, work_dir, device=device, progress=_mprog)
        mesh_video = str(mp)
    except Exception as e:
        _emit(progress_cb, StageEvent("mesh", "progress",
                                      f"mesh viewer 실패(스킵): {e}", 1.0))
    result.setdefault("paths", {})["mesh_video"] = mesh_video
    return result
