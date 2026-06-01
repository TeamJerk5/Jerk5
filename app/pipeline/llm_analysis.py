"""
pipeline/llm_analysis.py — 판정 영상에 대한 Gemini 코멘트.

- 실패(no-lift) 판정: IWF TCRR 2025 규정 기반 실패 원인 분석
  (팀원 cmkkws/LLM_FAILURE_DETECTOR analyze_video.py 프롬프트 이식).
- 성공 판정: 기술 코칭 피드백 (잘된 점 + 개선점 + 교정 드릴).

두 경우 모두 사용자 입력 메타데이터(성별/연령부/체급/시도무게/메모)를 프롬프트에
실제 값으로 주입한다. 입력소스는 로컬 job_dir 영상(_resolve_input_video).

app.py 는 analyze_video(result, model) -> LLMComment 를 호출하고,
comment.kind ('fail' | 'coaching') 로 렌더를 분기한다.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from pipeline.config import APP_ROOT, STORAGE_DIR


DEFAULT_MODEL = "gemini-3.5-flash"   # 팀원 analyze_video.py 기본값 그대로


@dataclass
class LLMComment:
    data: dict           # fail: failure_segment+reasons / coaching: overall+strengths+improvements
    model: str
    video_bytes: int
    cached: bool         # 캐시 제거 → 항상 False (app.py 필드 호환용으로 유지)
    kind: str = "fail"   # 'fail' (IWF 실패 분석) | 'coaching' (성공 코칭)


# 프롬프트(IWF 규정·판단 규칙)는 비공개로 pipeline/prompts.py 에 분리.
# analyze_video 가 build_prompt 를 거기서 import 한다(prompts.example.py 템플릿 참고).


# ============================================================
# .env loader (python-dotenv 의존성 없이 단순 KEY=VALUE 파싱)
# ============================================================
def _load_env_file() -> None:
    env_path = Path(APP_ROOT) / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _get_api_key() -> Optional[str]:
    if not os.environ.get("GEMINI_API_KEY"):
        _load_env_file()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    return key or None


# ============================================================
# 입력 영상 결정 — trimmed > original > overlay (로컬, PG/GCS 대체)
# ============================================================
def _resolve_input_video(result: dict) -> Optional[str]:
    job_id = result.get("job_id")
    if not job_id:
        return None
    job_dir = os.path.join(STORAGE_DIR, job_id)
    # 사용자가 자른 구간 (분석 시점에 ffmpeg 으로 잘라낸 mp4) 우선
    trimmed = os.path.join(job_dir, "input_trimmed.mp4")
    if os.path.exists(trimmed) and os.path.getsize(trimmed) > 0:
        return trimmed
    # 원본
    for ext in (".mp4", ".MP4", ".mov", ".MOV", ".mkv", ".webm"):
        p = os.path.join(job_dir, f"input{ext}")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    # 최후: 오버레이 영상
    return (result.get("paths") or {}).get("overlay_video")


# ============================================================
# Files API 업로드 대기 (팀원 analyze_video.py 의 wait_until_active 그대로)
# ============================================================
def wait_until_active(client, uploaded_file):
    while uploaded_file.state and uploaded_file.state.name == "PROCESSING":
        time.sleep(5)
        uploaded_file = client.files.get(name=uploaded_file.name)

    if not uploaded_file.state or uploaded_file.state.name != "ACTIVE":
        raise RuntimeError(f"Uploaded file is not active: {uploaded_file.state}")

    return uploaded_file


# ============================================================
# 응답 JSON 파싱 (app 의 카드 렌더가 dict 를 받도록 — 통합 글루)
# ============================================================
def _parse_response_json(response) -> dict:
    try:
        text = (response.text or "").strip()
    except Exception:
        text = ""

    if not text:
        finish = None
        try:
            finish = response.candidates[0].finish_reason
            finish = getattr(finish, "name", str(finish))
        except Exception:
            pass
        hint = ""
        if finish and "MAX_TOKEN" in str(finish).upper():
            hint = " (출력 토큰 한도 초과 — 영상이 길거나 응답이 김)"
        elif finish and "SAFETY" in str(finish).upper():
            hint = " (안전 필터 차단)"
        raise RuntimeError(f"Gemini 응답이 비어있습니다 (finish_reason={finish}){hint}")

    if text.startswith("```"):
        text = text.strip("`").strip()
        if text[:4].lower() == "json":
            text = text[4:].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import re
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        raise RuntimeError(f"JSON 파싱 실패 — raw(앞 600자)={text[:600]}")


# ============================================================
# 메인 진입점 — 판정(성공/실패)에 따라 코칭/실패분석 자동 분기
# ============================================================
def analyze_video(result: dict, model: str = DEFAULT_MODEL) -> LLMComment:
    """
    판정 영상을 Gemini 에 넣고 JSON 코멘트를 받아온다.
      - 실패 판정 → IWF 규정 기반 실패 원인 (kind='fail')
      - 성공 판정 → 기술 코칭 피드백   (kind='coaching')
    두 경우 모두 result['metadata'] 를 프롬프트에 실제 값으로 주입한다.

    예외:
      - RuntimeError("GEMINI_API_KEY 누락")
      - RuntimeError("분석할 영상 파일을 찾지 못했습니다")
      - RuntimeError(빈 응답 / JSON 파싱 실패 — 사유 포함)
      - google.genai 예외는 그대로 throw
    """
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY 가 .env 에 설정되지 않았습니다. "
            "프로젝트 루트의 .env 에 키를 채워넣어주세요."
        )

    # 모델은 .env / 환경변수(GEMINI_MODEL_NAME)로 덮어쓸 수 있다.
    if model == DEFAULT_MODEL:
        model = os.environ.get("GEMINI_MODEL_NAME", DEFAULT_MODEL)

    video_path = _resolve_input_video(result)
    if not video_path or not os.path.exists(video_path):
        job_id = result.get("job_id") or "unknown"
        raise RuntimeError(f"분석할 영상 파일을 찾지 못했습니다 (job_id={job_id})")

    lift_type = result.get("lift_type")
    metadata = result.get("metadata") or {}
    lift_label = result.get("lift_label") or lift_type
    verdict = result.get("verdict") or {}
    is_success = verdict.get("verdict_idx") == 1

    try:
        from pipeline.prompts import build_prompt
    except ImportError as e:
        raise RuntimeError(
            "LLM 프롬프트 모듈(pipeline/prompts.py)이 없습니다. "
            "prompts.example.py 를 prompts.py 로 복사해 작성하세요."
        ) from e
    prompt = build_prompt(lift_type, metadata=metadata,
                          lift_label=lift_label, is_success=is_success)

    client = genai.Client(api_key=api_key)

    # 영상 업로드 (Files API) — 팀원 방식 (mime 고정 video/mp4)
    uploaded_file = client.files.upload(
        file=video_path,
        config=types.UploadFileConfig(mime_type="video/mp4"),
    )
    uploaded_file = wait_until_active(client, uploaded_file)

    # 출력/호출 설정 — 팀원 analyze_video.py 그대로
    response = client.models.generate_content(
        model=model,
        contents=[uploaded_file, prompt],
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=8192,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )

    data = _parse_response_json(response)

    return LLMComment(
        data=data,
        model=model,
        video_bytes=os.path.getsize(video_path),
        cached=False,
        kind=("coaching" if is_success else "fail"),
    )
