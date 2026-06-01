"""prompts.example.py — LLM 프롬프트 템플릿 (공개).

이 파일을 같은 폴더의 ``prompts.py`` 로 복사한 뒤, 실제 IWF 규정·판단 규칙을
채워 사용하세요. ``prompts.py`` 는 .gitignore 되어 저장소에 올라가지 않습니다
(비공개 프롬프트). ``llm_analysis.analyze_video`` 가 ``build_prompt(...)`` 를
import 해서 호출하며, 출력 JSON 구조는 app.py 렌더와의 계약이므로 그대로 유지하세요.
"""
from typing import Optional


# ============================================================
# IWF 규정 — 실제 규정 항목을 prompts.py 에 채우세요.
# ============================================================
COMMON_IWF_RULES = """
- (IWF 공통 실패 규정 항목들을 여기에 작성: 예) IWF 2.5.1.x ...)
"""

SNATCH_IWF_RULES = """
- (Snatch 전용 규정 항목)
"""

CLEAN_JERK_IWF_RULES = """
- (Clean & Jerk 전용 규정 항목)
"""


def normalize_lift_type(value):
    if not value:
        raise RuntimeError("lift_type is required.")
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"snatch", "인상"}:
        return "snatch"
    if normalized in {"clean_jerk", "clean&jerk", "clean_and_jerk", "cj", "용상"}:
        return "clean_jerk"
    raise RuntimeError(f"Unsupported lift_type: {value}")


def _format_user_info(metadata: Optional[dict], lift_label: str) -> str:
    """사용자 입력 메타데이터(성별/연령부/체급/시도무게/메모)를 프롬프트 주입 텍스트로."""
    md = metadata or {}
    lines = [f"   - 동작 종류: {lift_label}"]
    if md.get("gender"):
        lines.append(f"   - 성별: {md['gender']}")
    if md.get("age_group"):
        lines.append(f"   - 부: {md['age_group']}부")
    if md.get("weight_class"):
        lines.append(f"   - 체급: {md['weight_class']}kg")
    w = md.get("attempt_weight_kg")
    if w is not None:
        try:
            lines.append(f"   - 시도 무게: {float(w):.1f}kg")
        except (TypeError, ValueError):
            pass
    if md.get("caption"):
        lines.append(f"   - 사용자 메모: {md['caption']}")
    return "\n".join(lines)


def build_failure_prompt(lift_type, user_info_block):
    """실패(no-lift) 판정 영상용 프롬프트. IWF 규정 근거 + 교정 코칭을 요구.

    prompts.py 에 실제 지시문을 작성하세요. 출력 JSON 구조(아래)는 app 렌더 계약.
    """
    normalize_lift_type(lift_type)
    return f"""
(여기에 IWF 규정 기반 실패-원인 분석 프롬프트를 작성하세요.)

사용자 입력 정보:
{user_info_block}

[사용 가능한 IWF 공통 근거]
{COMMON_IWF_RULES.strip()}

출력은 아래 JSON 형식만 (다른 텍스트 금지):
{{
  "failure_segment": {{"start_sec": 0.0, "end_sec": 0.0, "description": ""}},
  "reasons": [{{"rule_section": "IWF 2.x.x", "rule_summary": "", "video_evidence": "", "explanation": ""}}],
  "corrections": [{{"point": "", "detail": "", "drill": ""}}],
  "next_attempt_advice": ""
}}
"""


def build_coaching_prompt(lift_type, user_info_block):
    """성공 판정 영상용 기술 코칭 프롬프트 (잘된 점 + 개선점 + 드릴).

    prompts.py 에 실제 지시문을 작성하세요. 출력 JSON 구조(아래)는 app 렌더 계약.
    """
    normalize_lift_type(lift_type)
    return f"""
(여기에 성공 동작 기술 코칭 프롬프트를 작성하세요.)

사용자 입력 정보:
{user_info_block}

출력은 아래 JSON 형식만 (다른 텍스트 금지):
{{
  "overall": "",
  "strengths": ["", ""],
  "improvements": [{{"point": "", "detail": "", "drill": ""}}]
}}
"""


def build_prompt(lift_type, metadata=None, lift_label=None, is_success=False):
    """판정 결과(is_success)에 따라 실패 분석 / 성공 코칭 프롬프트를 만든다."""
    user_info = _format_user_info(metadata, lift_label or lift_type)
    if is_success:
        return build_coaching_prompt(lift_type, user_info)
    return build_failure_prompt(lift_type, user_info)
