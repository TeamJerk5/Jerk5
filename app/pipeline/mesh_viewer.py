"""3D mesh hologram viewer (front+side dual view).

gsplat needs its CUDA-build environment (conda env DLLs + cached extension), so
we run the mesh extract + render as a subprocess through ``mesh_gs_poc/env.bat``
rather than in-process (in-process load fails without the activated env). NLF
SMPL-X verts -> cyan hologram dual-view mp4.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Optional

from configs.paths import MESH_GS_DIR

MESH_DIR = MESH_GS_DIR          # ../service/mesh_gs_poc (env.bat 하드코딩 위치)
ENV_BAT = MESH_DIR / "env.bat"

ProgressFn = Optional[Callable[[str, float], None]]


def _run(args: list[str], label: str) -> None:
    r = subprocess.run(["cmd", "/c", str(ENV_BAT), *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        tail = (r.stdout or "")[-1500:] + "\n" + (r.stderr or "")[-800:]
        raise RuntimeError(f"mesh step failed [{label}] (exit {r.returncode}):\n{tail}")


def generate_mesh_viewer(
    video_path: Path,
    output_dir: Path,
    device: str = "cuda",
    progress: ProgressFn = None,
    frames=None,
    fps=None,
) -> Path:
    """Extract SMPL-X mesh (NLF) + render front/side hologram dual-view mp4.

    Returns the dual_view.mp4 path. Runs via env.bat subprocess (gsplat env)."""
    output_dir = Path(output_dir)
    mesh_dir = output_dir / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    def _report(s: str, f: float) -> None:
        if progress is not None:
            progress(s, f)

    # SMPL-X extraction IN-PROCESS (reuse the skeleton step's cached NLF). A 2nd
    # NLF process on the same GPU deadlock-stalls against the in-process one.
    _report("Mesh: NLF SMPL-X 정점 추출 (in-process)", 0.0)
    from pipeline.skeleton import extract_smplx_verts
    extract_smplx_verts(video_path, mesh_dir, device, frames=frames, fps=fps)

    # only the gsplat render needs the build-env subprocess (no NLF here).
    _report("Mesh: dual-view 홀로그램 렌더 (gsplat)", 0.6)
    # --elev 음수 = 카메라를 위로 올려 내려다보는 각도(gs_dual 기본 +10 은 아래서 올려다봄).
    # tan_scale/thin ↓ = surfel 을 작고 얇게 → 더 날렵하고 또렷(점묘적)한 홀로그램.
    _run([str(MESH_DIR / "gs_dual.py"), "--in_dir", str(mesh_dir),
          "--elev", "-15", "--tan_scale", "0.8", "--thin", "0.15"], "render")

    out = mesh_dir / "dual_view.mp4"
    if not out.exists():
        raise FileNotFoundError(f"mesh viewer produced no output at {out}")
    _report("Mesh viewer 완료", 1.0)
    return out


if __name__ == "__main__":  # standalone smoke test
    import sys
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"C:/path/to/sample_clip.mp4")
    out = generate_mesh_viewer(clip, Path("outputs/_test_mesh"),
                               progress=lambda s, f: print(f"  [{f*100:3.0f}%] {s}", flush=True))
    print("MESH_VIEWER_OK ->", out)
