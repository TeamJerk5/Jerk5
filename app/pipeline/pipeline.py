"""
pipeline/pipeline.py — run_pipeline 진입점.

app.py 가 `from pipeline.pipeline import run_pipeline, StageEvent` 로 import 한다.
실제 구현은 orchestrate.py (NLF 백엔드 오케스트레이션 + StageEvent). 팀 레포의
pipeline.pipeline 자리를 유지해 import 경로를 안정적으로 둔다.
"""
from pipeline.orchestrate import (  # noqa: F401
    StageEvent, run_pipeline, generate_mesh_for_result,
)

__all__ = ["run_pipeline", "StageEvent", "generate_mesh_for_result"]
