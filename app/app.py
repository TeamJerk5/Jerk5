"""
app.py — Jerk5 Referee, redesigned with reference-faithful Pretendard 800 type
and a denser bento-grid hero / status / pipeline strip / footer layout.

Features in this revision:
  - Hero in 2-col bento: title (left) + status card (right)
  - Pipeline ticker strip below hero
  - Upload column has Instagram-story style live clip preview (st.video
    start_time/end_time, loops the trimmed range as the slider moves)
  - Form column has 시도 무게 / 체급 / 성별 / 연령대 / 캡션
  - Result section: verdict + meta grid → 3-col visualization → timings → footer
"""
from __future__ import annotations  # Python 3.9 호환: PEP 604 union(X | None) 등 lazy 평가

import os
import time
import uuid
import subprocess


def _patch_mmengine_registry():
    """
    Make mmpose registry re-registration idempotent.

    Streamlit reruns the script on each interaction and (on file changes) may
    clear modules from sys.modules. When `from mmpose.apis import init_model`
    fires a second time, mmpose/registry.py re-executes, builds a new
    `Registry('runner', parent=MMENGINE_RUNNERS)`, and mmengine's parent
    asserts that scope 'mmpose' isn't already a child — but it IS, from the
    previous run. We replace the assert with a silent overwrite.
    """
    try:
        from mmengine.registry import Registry
        if getattr(Registry, "_jerk5_patched", False):
            return
        _orig = Registry._add_child

        def _safe_add_child(self, registry):
            if registry.scope in self.children:
                self.children[registry.scope] = registry
                return
            _orig(self, registry)

        Registry._add_child = _safe_add_child
        Registry._jerk5_patched = True
    except Exception:
        pass


_patch_mmengine_registry()


import cv2
import streamlit as st

from pipeline.config import STORAGE_DIR, DEVICE
from pipeline.pipeline import run_pipeline, StageEvent, generate_mesh_for_result
from pipeline.llm_analysis import analyze_video, DEFAULT_MODEL as LLM_MODEL


st.set_page_config(
    page_title="Jerk5 Referee",
    page_icon="·",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# NLF prewarm — 부팅 시 1회 (in-process 상주).
# 판정 head(detect_poses)는 여기서 동기 예열 → 부팅 직후 판정 즉시 가능.
# mesh head(detect_smpl) + GCN 5-fold 판정 모델은 warmup_nlf 가 백그라운드
# 스레드로 예열한다(사용자가 업로드/메타 입력하는 동안 완료). 본 분석은
# wait_for_warmup() 으로 예열 완료 후 진입하므로 모든 단계가 warm 상태로 돈다:
# mesh cold 168s→warm 16s, classify 첫 분석 8.8s→~1s (cold 회피 = 본 분석 단축).
# TorchScript 프로파일 + cudnn autotune 은 batch=_FRAME_BATCH 로 태워야 실제
# 추론 배치에서 autotune 이 재발하지 않는다(skeleton 첫 분석 146s→4.6s).
# 팀의 subprocess 격리를 버린 대신 NLF(~3GB)를 streamlit 프로세스에 상주시켜
# service 수준 속도를 회복한다. @st.cache_resource 라 프로세스당 1회만 실행.
# ============================================================
@st.cache_resource(show_spinner=False)   # 로딩 표시는 헤더 렌더 뒤 커스텀 카드로(아래)
def _prewarm_nlf(dev: str) -> bool:
    try:
        from pipeline.skeleton import warmup_nlf
        return warmup_nlf(dev)
    except Exception:
        return False
# 호출은 헤더(nav/hero) 렌더 직후로 이동 — 헤더를 먼저 보여주고 그 아래에서 워밍업.

WEIGHT_CLASSES_MEN = ["55", "61", "67", "73", "81", "89", "96", "102", "109", "+109"]
WEIGHT_CLASSES_WOMEN = ["45", "49", "55", "59", "64", "71", "76", "81", "87", "+87"]


# ============================================================
# Style — Pretendard ExtraBold display, soft hairlines, bento layout
# ============================================================
st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>
<link rel="stylesheet"
      href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css">
<!-- Material Symbols (Rounded) — Streamlit ligature-driven icons (upload,
     keyboard_arrow_right, etc.) need this. display=block prevents flash. -->
<link rel="stylesheet"
      href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..700,0..1,-50..200&display=block">

<style>
  :root {
    --bg: #ffffff;
    --fg: #0a0a0a;
    --fg-muted: #6e6e6e;
    --fg-faint: #b0b0b0;
    --line: #d4d4d4;
    --line-input: #a8a8a8;
    --line-strong: #1a1a1a;
    --surface: #f7f7f5;
    --surface-2: #fafafa;
    --font:
      "Pretendard Variable", "Pretendard", "Apple SD Gothic Neo",
      system-ui, -apple-system, "Segoe UI", sans-serif;
  }

  /* Streamlit chrome — hide menus, sidebar */
  #MainMenu, footer, header { visibility: hidden; }
  [data-testid="stSidebar"],
  [data-testid="stSidebarNav"],
  [data-testid="collapsedControl"] { display: none !important; }

  /* Restore Material Symbols on Streamlit's icon spans.
     My global font-family override (Pretendard) wiped the icon font from
     these spans, so ligature names like "upload" / "keyboard_arrow_right"
     were rendering as literal text. Force the icon font back with high
     specificity, and turn on `liga` so the ligature → glyph substitution
     happens. */
  [data-testid="stIconMaterial"],
  [data-testid="stMaterialIcon"],
  [data-testid="stStatusIcon"],
  span[data-testid*="Icon"],
  span[data-testid*="Material"],
  .material-symbols-rounded,
  .material-symbols-outlined,
  .material-symbols-sharp,
  .material-icons,
  .material-icons-outlined,
  .material-icons-rounded,
  span[class*="material-symbols"],
  span[class*="material-icons"] {
    font-family:
      "Material Symbols Rounded",
      "Material Symbols Outlined",
      "Material Icons",
      "Material Icons Outlined",
      sans-serif !important;
    font-weight: 400 !important;
    font-style: normal !important;
    text-transform: none !important;
    letter-spacing: normal !important;
    word-wrap: normal !important;
    white-space: nowrap !important;
    direction: ltr !important;
    font-feature-settings: "liga" !important;
    -webkit-font-feature-settings: "liga" !important;
    -webkit-font-smoothing: antialiased !important;
    line-height: 1 !important;
    font-variation-settings:
      "FILL" 0,
      "wght" 400,
      "GRAD" 0,
      "opsz" 24;
  }

  .block-container {
    max-width: 1280px !important;
    padding-top: 3rem !important;
    padding-bottom: 5rem !important;
    padding-left: 3vw !important;
    padding-right: 3vw !important;
  }

  /* Single font everywhere — Pretendard handles KR + Latin */
  html, body, .stApp, [class*="st-"], [class*="css-"],
  div, span, p, label, h1, h2, h3, h4, h5, h6,
  button, input, textarea, select, .stMarkdown, .stMarkdown * {
    font-family: var(--font);
  }
  html, body, .stApp {
    background: var(--bg) !important;
    color: var(--fg);
  }
  body {
    font-feature-settings: "ss01", "cv11";
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
    letter-spacing: -0.012em;
  }
  ::selection { background: var(--fg); color: var(--bg); }
  /* Pretendard has no italic — strip browser-synthesized italics */
  i, em, cite, [style*="italic"] { font-style: normal !important; }

  /* ── KILL every red / colored accent — keep B&W ──── */
  [data-testid="stProgressBar"] > div > div { background: var(--fg) !important; }
  div[role="radio"] > div { background: var(--fg) !important; }
  [data-baseweb="checkbox"] [aria-checked="true"] > div {
    background: var(--fg) !important; border-color: var(--fg) !important;
  }
  [data-baseweb="slider"] [role="slider"] { background: var(--fg) !important; border-color: var(--fg) !important; }
  [data-baseweb="slider"] div[style*="background"] { background-color: var(--fg) !important; }

  /* ── Hidden clip-range value carrier ────────────────────
     The Instagram-style trim overlay (in an iframe) commits the dragged
     start/end into this text_input via aria-label match. We hide it
     visually but KEEP it in the DOM so the iframe JS can write to it. */
  .st-key-clip_range_str {
    position: absolute !important;
    left: -9999px !important;
    width: 1px !important;
    height: 0 !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
  }
  [data-testid="stSpinner"] > div { border-top-color: var(--fg) !important; }
  [data-testid="stAlert"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--line) !important;
    border-left: 3px solid var(--fg) !important;
    color: var(--fg) !important;
    border-radius: 2px !important;
  }
  a, a:visited {
    color: var(--fg) !important;
    text-decoration: underline;
    text-underline-offset: 3px;
  }

  /* ── Top nav bar (sticky) ──────────────────────── */
  .top-nav {
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(255, 255, 255, 0.93);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.9rem 0.2rem;
    margin: -1rem 0 2rem 0;
    border-bottom: 1px solid var(--line);
  }
  .top-nav .brand {
    font-size: 11px;
    letter-spacing: 0.18em;
    font-weight: 800;
    color: var(--fg);
    text-transform: uppercase;
  }
  .top-nav .brand .ver {
    color: var(--fg-faint);
    font-weight: 500;
    margin-left: 0.6rem;
    letter-spacing: 0.14em;
  }
  .top-nav .nav-links { display: flex; gap: 1.6rem; }
  .top-nav .nav-links a {
    font-size: 10.5px;
    letter-spacing: 0.14em;
    color: var(--fg-muted) !important;
    text-decoration: none !important;
    text-transform: uppercase;
    font-weight: 600;
    transition: color 0.15s ease;
  }
  .top-nav .nav-links a:hover { color: var(--fg) !important; }

  /* anchor offset so nav doesn't cover target */
  .sec-anchor {
    display: block;
    position: relative;
    top: -70px;
    visibility: hidden;
  }

  /* ── Hero — bento 2-col ──────────────────────────── */
  .hero-grid {
    display: grid;
    grid-template-columns: 1.6fr 1fr;
    gap: 0;
    border-top: 1px solid var(--line-strong);
    border-bottom: 1px solid var(--line);
    margin-bottom: 0;
  }
  @media (max-width: 900px) {
    .hero-grid { grid-template-columns: 1fr; }
  }
  .hero-left {
    padding: 3.5rem 2.5rem 3rem 0;
    border-right: 1px solid var(--line);
  }
  @media (max-width: 900px) {
    .hero-left { border-right: none; border-bottom: 1px solid var(--line); padding-right: 0; }
  }
  .hero-meta {
    font-size: 10.5px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--fg-muted);
    font-weight: 600;
    margin-bottom: 1.5rem;
    font-feature-settings: "tnum";
  }
  .hero-meta .dash { color: var(--fg-faint); margin: 0 0.5rem; }
  .hero-title {
    font-size: clamp(36px, 5.0vw, 64px);
    font-weight: 800;
    white-space: nowrap;
    letter-spacing: -0.040em;
    line-height: 0.92;
    color: var(--fg);
    margin: 0;
  }
  .hero-title .light {
    font-weight: 300;
    color: var(--fg-muted);
    letter-spacing: -0.030em;
  }
  .hero-title .subline {
    display: block;
    margin-top: 0.1em;
    font-size: 1em;
    font-weight: 300;
    color: var(--fg-muted);
    letter-spacing: -0.020em;
    line-height: 1;
    text-transform: none;
  }
  .hero-sub {
    font-size: 15px;
    line-height: 1.65;
    color: var(--fg-muted);
    margin: 1.6rem 0 0 0;
    max-width: 520px;
    letter-spacing: -0.005em;
  }
  .hero-tag-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1.6rem;
  }
  .tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border: 1px solid var(--line);
    border-radius: 999px;
    font-size: 10.5px;
    letter-spacing: 0.06em;
    color: var(--fg-muted);
    font-weight: 500;
    text-transform: uppercase;
  }
  .tag .dot { width: 5px; height: 5px; background: var(--fg); border-radius: 50%; }

  /* Hero right — labeled status grid (5 rows, k/v layout) */
  .hero-right {
    padding: 3rem 0 3rem 2.5rem;
    display: flex;
    flex-direction: column;
    gap: 1.3rem;
    justify-content: center;   /* match hero-left vertical center */
  }
  @media (max-width: 900px) { .hero-right { padding: 2rem 0 1rem 0; } }
  .status-row {
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 12px;
    align-items: baseline;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid var(--line);
  }
  .status-row:last-child { border-bottom: none; }
  .status-k {
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-faint);
    font-weight: 600;
  }
  .status-v {
    font-size: 14px;
    color: var(--fg);
    font-weight: 600;
    letter-spacing: -0.005em;
    text-align: right;
    justify-self: end;
  }
  .status-v.muted { color: var(--fg-muted); font-weight: 500; }
  .status-v .ok { color: var(--fg); }
  .status-v .ok::before {
    content: "";
    display: inline-block;
    width: 6px; height: 6px;
    background: var(--fg);
    border-radius: 50%;
    margin-right: 7px;
    vertical-align: 1px;
  }

  /* ── Recording guidelines (always-open card) ───── */
  .guidelines-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-left: 3px solid var(--fg);
    padding: 1.1rem 1.5rem 1.2rem 1.5rem;
    margin: 1.6rem 0 1.0rem 0;
  }
  .guidelines-card .kicker {
    font-size: 17px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--fg);
    font-weight: 800;
    padding-bottom: 0.7rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--line);
  }
  .guidelines-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    column-gap: 2.0rem;
    row-gap: 0.5rem;
  }
  @media (max-width: 900px) {
    .guidelines-grid { grid-template-columns: repeat(2, 1fr); }
  }
  @media (max-width: 600px) {
    .guidelines-grid { grid-template-columns: 1fr; }
  }
  .guidelines-grid .g-item {
    position: relative;
    padding: 0.2rem 0 0.2rem 0.95rem;
  }
  /* Bullet (▪) glyph in place of the dashed column divider. */
  .guidelines-grid .g-item::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0.6rem;
    width: 4px;
    height: 4px;
    background: var(--fg);
  }
  .guidelines-grid .g-key {
    font-size: 10.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-muted);
    font-weight: 700;
    margin-bottom: 0.2rem;
  }
  .guidelines-grid .g-val {
    font-size: 12.5px;
    color: var(--fg);
    line-height: 1.45;
    font-weight: 500;
  }

  /* ── Pipeline strip ─────────────────────────────── */
  .pipeline-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0;
    border-bottom: 1px solid var(--line);
    margin-bottom: 0;
  }
  @media (max-width: 900px) {
    .pipeline-strip { grid-template-columns: repeat(2, 1fr); }
  }
  .pipeline-step {
    padding: 1.3rem 1.4rem;
    border-right: 1px solid var(--line);
    position: relative;
  }
  .pipeline-step:last-child { border-right: none; }
  .pipeline-step .num {
    font-size: 10px;
    letter-spacing: 0.14em;
    color: var(--fg-faint);
    font-weight: 600;
    margin-bottom: 0.45rem;
  }
  .pipeline-step .name {
    font-size: 14px;
    font-weight: 700;
    letter-spacing: -0.010em;
    color: var(--fg);
    margin-bottom: 0.2rem;
  }
  .pipeline-step .sub {
    font-size: 11px;
    color: var(--fg-muted);
    letter-spacing: -0.003em;
  }

  /* ── Eyebrow / section header ───────────────────── */
  .eyebrow {
    display: flex;
    align-items: center;
    gap: 14px;
    margin: 3.5rem 0 1.4rem 0;
    font-size: 12.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-muted);
    font-weight: 700;
  }
  .eyebrow::before {
    content: "";
    width: 6px; height: 6px;
    background: var(--fg);
    border-radius: 50%;
    flex-shrink: 0;
  }
  .eyebrow .n { color: var(--fg); margin-right: 2px; font-weight: 800; }

  /* ── Verdict ────────────────────────────────────── */
  .verdict {
    background: var(--surface);
    padding: 3rem 2rem;
    text-align: center;
    min-height: 320px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    border-radius: 2px;
  }
  .verdict-mark {
    font-size: 56px;
    line-height: 1;
    color: var(--fg);
    margin-bottom: 0.4rem;
    font-weight: 800;
  }
  .verdict-label {
    font-size: clamp(48px, 5.5vw, 80px);
    font-weight: 800;
    letter-spacing: -0.032em;
    line-height: 1.0;
    color: var(--fg);
  }
  .verdict-pct {
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-muted);
    margin-top: 1.3rem;
    font-weight: 600;
  }

  /* ── Meta grid ──────────────────────────────────── */
  .meta-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-auto-rows: 1fr;
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    min-height: 320px;
    height: 100%;
    border-radius: 2px;
    overflow: hidden;
  }
  .meta-cell {
    padding: 1.1rem 1.3rem;
    background: var(--bg);
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-width: 0;
  }
  .meta-k {
    display: block;
    font-size: 9.5px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--fg-faint);
    font-weight: 600;
    margin-bottom: 0.5rem;
  }
  .meta-v {
    font-size: 14.5px;
    color: var(--fg);
    font-weight: 600;
    letter-spacing: -0.005em;
    line-height: 1.3;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* ── LLM analysis report card ───────────────────── */
  .report-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-left: 3px solid var(--fg);
    padding: 1.6rem 1.8rem;
    border-radius: 2px;
    margin: 0.5rem 0 1rem 0;
  }
  .report-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 1rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid var(--line);
  }
  .report-head .kicker {
    font-size: 10.5px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--fg);
    font-weight: 700;
  }
  .report-head .status-tag {
    font-size: 9.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-muted);
    font-weight: 600;
    padding: 3px 8px;
    border: 1px solid var(--line);
    border-radius: 999px;
  }
  .report-body {
    font-size: 13.5px;
    color: var(--fg-muted);
    line-height: 1.75;
    letter-spacing: -0.003em;
  }
  .report-body .sample {
    margin-top: 0.8rem;
    padding: 0.8rem 1rem;
    background: var(--bg);
    border: 1px dashed var(--line);
    font-size: 12.5px;
    color: var(--fg);
    line-height: 1.7;
  }
  .report-body .sample .quote-mark {
    color: var(--fg-faint);
    font-weight: 800;
    margin-right: 4px;
  }

  /* ── Mesh / video placeholder ──────────────────── */
  .viz-cap {
    font-size: 10.5px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--fg-muted);
    font-weight: 700;
    margin: 0 0 0.4rem 0;
  }
  .mesh-card {
    background: var(--surface);
    border: 1px solid var(--line);
    min-height: 280px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 2rem 1rem;
    text-align: center;
    border-radius: 2px;
  }
  .mesh-title {
    font-size: 10.5px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--fg);
    font-weight: 700;
    margin-bottom: 0.5rem;
  }
  .mesh-note {
    font-size: 11px;
    letter-spacing: 0.02em;
    color: var(--fg-muted);
    font-weight: 500;
    line-height: 1.6;
  }

  /* ── Buttons ───────────────────────────────────── */
  .stButton > button[kind="primary"],
  .stFormSubmitButton > button[kind="primary"] {
    background: var(--fg) !important;
    color: var(--bg) !important;
    border: 1px solid var(--fg) !important;
    border-radius: 2px !important;
    padding: 0.85rem 1.6rem !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    letter-spacing: 0.02em !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.5rem !important;
    transition: background 0.18s ease, color 0.18s ease;
  }
  /* Force the inner Material icon on the primary button to size correctly */
  .stButton > button[kind="primary"] [data-testid="stIconMaterial"],
  .stFormSubmitButton > button[kind="primary"] [data-testid="stIconMaterial"] {
    font-size: 18px !important;
    line-height: 1 !important;
  }
  .stButton > button[kind="primary"]:hover,
  .stFormSubmitButton > button[kind="primary"]:hover {
    background: var(--bg) !important;
    color: var(--fg) !important;
  }
  .stButton > button[kind="primary"]:focus,
  .stFormSubmitButton > button[kind="primary"]:focus {
    box-shadow: none !important;
    outline: 1px solid var(--fg) !important;
    outline-offset: 2px;
  }
  .stButton > button:not([kind="primary"]) {
    background: var(--bg) !important;
    color: var(--fg) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }
  .stButton > button:not([kind="primary"]):hover {
    border-color: var(--fg) !important;
    color: var(--fg) !important;
  }
  .stDownloadButton button {
    background: var(--bg) !important;
    color: var(--fg) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }
  .stDownloadButton button:hover { border-color: var(--fg) !important; }

  /* ── Form inputs ───────────────────────────────── */
  /* Dropzone — compact horizontal layout */
  [data-testid="stFileUploaderDropzone"] {
    background: var(--surface-2) !important;
    border: 1px dashed var(--line) !important;
    border-radius: 2px !important;
    min-height: 56px !important;
    padding: 0.5rem 0.8rem !important;
  }
  [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--fg-faint) !important; }
  [data-testid="stFileUploaderDropzoneInstructions"] {
    flex-direction: row !important;
    align-items: center !important;
    gap: 0.7rem !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"] > div {
    flex-direction: row !important;
    align-items: center !important;
    gap: 0.4rem !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"] span {
    font-size: 12px !important;
    color: var(--fg) !important;
    line-height: 1.2 !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"] small {
    font-size: 10.5px !important;
    color: var(--fg-muted) !important;
    line-height: 1.2 !important;
  }
  [data-testid="stFileUploaderDropzone"] > button {
    font-size: 12px !important;
    padding: 0.35rem 0.9rem !important;
    min-height: 0 !important;
  }
  /* Uploaded file row — ultra compact, single row */
  [data-testid="stFileUploaderFile"],
  [data-testid="stFileUploadedFile"],
  section[data-testid="stFileUploader"] > div > div:not([data-testid="stFileUploaderDropzone"]) {
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
    font-size: 11.5px !important;
    line-height: 1.2 !important;
  }
  [data-testid="stFileUploaderFile"] > div,
  [data-testid="stFileUploadedFile"] > div {
    padding: 0.2rem 0.5rem !important;
    margin: 0 !important;
    min-height: 0 !important;
    align-items: center !important;
    gap: 0.4rem !important;
  }
  [data-testid="stFileUploaderFile"] *,
  [data-testid="stFileUploadedFile"] * {
    font-size: 11.5px !important;
    line-height: 1.2 !important;
  }
  [data-testid="stFileUploaderFile"] button,
  [data-testid="stFileUploadedFile"] button {
    padding: 1px !important;
    min-height: 0 !important;
    height: 18px !important;
    width: 18px !important;
  }
  /* Top wrapper of the whole file uploader — remove its own padding */
  section[data-testid="stFileUploader"] {
    padding: 0 !important;
  }
  section[data-testid="stFileUploader"] > div {
    padding: 0 !important;
    gap: 0.25rem !important;
  }
  /* Inputs — text / number / select all share the same outline.
     Use --line-input (darker than --line hairlines on cards) so the input
     border is clearly visible on white. */
  [data-baseweb="input"],
  [data-baseweb="base-input"],
  [data-baseweb="textarea"],
  [data-testid="stNumberInputContainer"],
  [data-testid="stNumberInputContainer"] > div,
  div[data-baseweb="select"] > div:first-child {
    border: 1px solid var(--line-input) !important;
    border-radius: 2px !important;
    background: var(--bg) !important;
    box-shadow: none !important;
    min-height: 38px !important;
  }
  /* Nested wrapper inside stNumberInputContainer — only one border, not two */
  [data-testid="stNumberInputContainer"] > div,
  [data-testid="stNumberInputContainer"] [data-baseweb="input"] {
    border: none !important;
  }
  [data-baseweb="input"]:focus-within,
  [data-baseweb="base-input"]:focus-within,
  [data-baseweb="textarea"]:focus-within,
  [data-testid="stNumberInputContainer"]:focus-within,
  div[data-baseweb="select"] > div:first-child:focus-within,
  div[data-baseweb="select"] > div:first-child:hover {
    border-color: var(--fg) !important;
    box-shadow: none !important;
  }
  /* Inner input/textarea — no border of its own */
  input[type="text"], input[type="number"], textarea, input {
    border: none !important;
    background: transparent !important;
    border-radius: 2px !important;
    box-shadow: none !important;
    outline: none !important;
  }
  /* Number input +/- step buttons — left hairline only, same input color */
  [data-testid="stNumberInputContainer"] > div > button,
  [data-testid="stNumberInputStepUp"],
  [data-testid="stNumberInputStepDown"] {
    border: none !important;
    border-left: 1px solid var(--line-input) !important;
    border-radius: 2px !important;
    background: var(--bg) !important;
    color: var(--fg) !important;
  }
  /* Hide the "Press Enter to apply" / step-instruction hint that appears
     below the number / text input when focused */
  [data-testid="InputInstructions"],
  [data-testid="stInputInstructions"],
  div[class*="InputInstructions"] {
    display: none !important;
  }

  /* ── Expander ──────────────────────────────────── */
  /* Streamlit nests a <details> inside [data-testid="stExpander"]; previously
     both had visible borders with different radii, so the rounded inner edge
     overlapped the square outer edge. Keep one rounded border on the outer
     wrapper and strip everything inside. */
  [data-testid="stExpander"] {
    border: 1px solid var(--line) !important;
    border-radius: 8px !important;
    background: var(--bg) !important;
    margin-bottom: 0.5rem;
    overflow: hidden;
  }
  [data-testid="stExpander"] details,
  [data-testid="stExpander"] > div,
  [data-testid="stExpander"] > div > div {
    border: none !important;
    background: transparent !important;
  }
  [data-testid="stExpander"] summary,
  [data-testid="stExpander"] details > summary {
    font-size: 12px !important;
    color: var(--fg) !important;
    font-weight: 600 !important;
    padding: 0.9rem 1.1rem !important;
    border: none !important;
    border-radius: 0 !important;
  }
  [data-testid="stExpander"] > div > div { padding: 0 1.1rem 1.1rem !important; }

  /* ── Video / data / code ───────────────────────── */
  video { border: 1px solid var(--line); border-radius: 2px !important; }
  pre, code {
    background: var(--surface-2) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
    color: var(--fg) !important;
    font-family: ui-monospace, "SF Mono", Menlo, monospace !important;
    font-size: 11.5px !important;
  }
  [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 2px; }

  /* ── Footer ────────────────────────────────────── */
  .site-footer {
    margin-top: 6rem;
    padding: 2.5rem 0 1rem;
    border-top: 1px solid var(--line-strong);
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 2rem;
    align-items: baseline;
  }
  @media (max-width: 700px) {
    .site-footer { grid-template-columns: 1fr; }
  }
  .footer-credits {
    font-size: 11px;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--fg-muted);
    font-weight: 600;
    line-height: 1.7;
  }
  .footer-credits b { color: var(--fg); font-weight: 700; }
  .footer-credits .dot { margin: 0 8px; color: var(--fg-faint); }
  .footer-stack {
    margin-top: 1rem;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-faint);
    font-weight: 500;
  }

  /* ── Scrollbar ────────────────────────────────── */
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--line); }
  ::-webkit-scrollbar-thumb:hover { background: var(--fg-faint); }

  /* ── Spinner + analyzing states ─────────────── */
  @keyframes wl-spin {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
  }
  .wl-spinner {
    display: inline-block;
    width: 14px;
    height: 14px;
    border: 2px solid var(--fg-faint);
    border-top-color: var(--fg);
    border-radius: 50%;
    animation: wl-spin 0.8s linear infinite;
    vertical-align: -2px;
    margin-right: 10px;
  }
  .wl-spinner.lg {
    width: 18px;
    height: 18px;
    border-width: 2.5px;
    vertical-align: -3px;
  }
  .analyzing-banner {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.9rem 0 0.4rem 0;
  }
  .analyzing-banner-text {
    font-family: 'Pretendard', sans-serif;
    font-weight: 800;
    font-size: clamp(22px, 2.4vw, 30px);
    letter-spacing: -0.022em;
    color: var(--fg);
  }
  .analyzing-banner .wl-spinner.lg {
    width: 22px;
    height: 22px;
    border-width: 3px;
    margin-right: 0;
  }
  .analyzing-banner .done-mark,
  .analyzing-banner .err-mark {
    display: inline-block;
    width: 22px;
    height: 22px;
    line-height: 22px;
    text-align: center;
    font-size: 20px;
    font-weight: 800;
    color: var(--fg);
  }
  .analyzing-banner.error .err-mark { color: var(--fg); }
  .rail-label {
    font-family: 'Pretendard', sans-serif;
    font-size: 22px;
    letter-spacing: -0.022em;
    color: var(--fg);
    font-weight: 800;
    padding: 0.6rem 0 0.7rem 0;
    border-bottom: 1px solid var(--line);
    margin-bottom: 0.6rem;
  }
  .rail-label.rail-err { color: var(--fg); }
  .stage-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 12px;
    border-left: 2px solid transparent;
    font-size: 13.5px;
    transition: background 120ms ease, color 120ms ease,
                border-color 120ms ease, opacity 120ms ease;
  }
  .stage-row .stage-mark {
    display: inline-block;
    width: 16px;
    text-align: center;
    font-size: 12px;
    font-weight: 800;
  }
  .stage-row .stage-id {
    display: inline-block;
    min-width: 58px;
    font-size: 10.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    font-weight: 700;
  }
  .stage-row .stage-name {
    flex: 1;
    font-weight: 600;
  }
  .stage-row .stage-status {
    font-size: 10.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-weight: 700;
  }
  .stage-row.stage-done .stage-status { color: var(--fg-faint); }
  .stage-row.stage-running .stage-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--fg);
  }
  .stage-row.stage-running .stage-status .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--fg);
    animation: wl-pulse 1.1s ease-in-out infinite;
  }
  @keyframes wl-pulse {
    0%, 100% { opacity: 1;   transform: scale(1); }
    50%      { opacity: 0.3; transform: scale(0.7); }
  }
  /* pending — 회색 + 더 흐리게 */
  .stage-row.stage-pending {
    color: var(--fg-faint);
    opacity: 0.55;
  }
  /* running — 가장 진함 + 좌측 인디케이터 바 + 살짝 surface */
  .stage-row.stage-running {
    color: var(--fg);
    background: var(--surface);
    border-left-color: var(--fg);
  }
  .stage-row.stage-running .stage-name { font-weight: 800; }
  /* done — 연하게 + 체크 + 경과시간 */
  .stage-row.stage-done {
    color: var(--fg-muted);
    opacity: 0.65;
  }
  .stage-row.stage-done .stage-mark { color: var(--fg); }

  /* ── NLF 워밍업 카드 (부팅 첫 세션 — 헤더 아래 본문 자리) ──── */
  .warmup-card {
    border: 1px solid var(--line);
    border-radius: 2px;
    background:
      linear-gradient(180deg, var(--surface) 0%, var(--surface-2) 100%);
    padding: 3.6rem 2rem 3.4rem;
    text-align: center;
    margin: 2.4rem 0;
  }
  .warmup-head {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.9rem;
    margin-bottom: 1.1rem;
  }
  .warmup-title {
    font-size: clamp(20px, 2.2vw, 28px);
    font-weight: 800;
    letter-spacing: -0.022em;
    color: var(--fg);
  }
  .warmup-sub {
    font-size: 13px;
    color: var(--fg-muted);
    line-height: 1.75;
    max-width: 540px;
    margin: 0 auto;
  }
  .warmup-bar {
    position: relative;
    width: min(360px, 70%);
    height: 3px;
    margin: 1.8rem auto 0;
    background: var(--line);
    overflow: hidden;
    border-radius: 2px;
  }
  .warmup-bar::after {
    content: "";
    position: absolute;
    top: 0; left: -40%;
    width: 40%; height: 100%;
    background: var(--fg);
    animation: wl-indeterminate 1.25s ease-in-out infinite;
  }
  @keyframes wl-indeterminate {
    0%   { left: -40%; }
    100% { left: 100%; }
  }
  .warmup-tags {
    margin-top: 1.5rem;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--fg-faint);
    font-weight: 600;
  }
</style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Session state
# ============================================================
for k, v in {"result": None, "uploaded_path": None, "job_id": None,
             "video_duration": None, "static_url": None,
             "video_aspect": None}.items():
    st.session_state.setdefault(k, v)


def _fmt_mmss(s: float) -> str:
    s = max(0.0, float(s))
    m = int(s) // 60
    sec = s - m * 60
    return f"{m:02d}:{sec:04.1f}"


def eyebrow(n: str, label: str):
    st.markdown(
        f'<div class="eyebrow"><span class="n">{n}</span>{label}</div>',
        unsafe_allow_html=True,
    )


def _render_coaching_body(comment, card_fn, _html) -> None:
    """성공 판정 코칭 카드 본문 (overall + strengths + improvements/drill)."""
    cdata = comment.data or {}
    overall = _html.escape(cdata.get("overall") or "")
    strengths = cdata.get("strengths") or []
    improvements = cdata.get("improvements") or []

    overall_html = ""
    if overall:
        overall_html = (
            '<div style="padding:0.9rem 1.1rem; border:1px solid var(--line); '
            'background:var(--bg); margin-bottom:1.1rem; font-size:13.5px; '
            'color:var(--fg); line-height:1.7;">' + overall + '</div>'
        )

    str_html = ""
    if strengths:
        items = "".join(
            '<li style="padding:0.4rem 0 0.4rem 1.2rem; '
            'border-top:1px solid var(--line); font-size:12.5px; color:var(--fg); '
            'line-height:1.6; list-style:none; position:relative;">'
            '<span style="position:absolute; left:0; font-weight:800;">&#10003;</span>'
            + _html.escape(str(s)) + '</li>'
            for s in strengths
        )
        str_html = (
            '<div style="font-size:10.5px; letter-spacing:0.16em; '
            'text-transform:uppercase; color:var(--fg-muted); font-weight:700; '
            'margin:0.3rem 0 0.4rem 0;">잘된 점</div>'
            '<ul style="margin:0 0 1.2rem 0; padding:0;">' + items + '</ul>'
        )

    imp_html = ""
    if improvements:
        rows = []
        for im in improvements:
            if isinstance(im, dict):
                point = _html.escape(im.get("point") or "")
                detail = _html.escape(im.get("detail") or "")
                drill = _html.escape(im.get("drill") or "")
            else:
                point, detail, drill = _html.escape(str(im)), "", ""
            rows.append(
                '<tr>'
                '<td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line); '
                'font-size:12.5px; font-weight:700; color:var(--fg); '
                'vertical-align:top; min-width:110px;">' + point + '</td>'
                '<td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line); '
                'font-size:12.5px; color:var(--fg-muted); line-height:1.65; '
                'vertical-align:top;">' + detail + '</td>'
                '<td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line); '
                'font-size:12.5px; color:var(--fg); line-height:1.6; '
                'vertical-align:top; min-width:130px;">'
                + drill + '</td></tr>'
            )
        imp_html = (
            '<div style="font-size:10.5px; letter-spacing:0.16em; '
            'text-transform:uppercase; color:var(--fg-muted); font-weight:700; '
            'margin:0.3rem 0 0.6rem 0;">개선 포인트 (' + str(len(improvements)) + ')</div>'
            '<table style="width:100%; border-collapse:collapse; '
            'border:1px solid var(--line); table-layout:auto;">'
            '<thead><tr style="background:var(--bg);">'
            '<th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px; '
            'letter-spacing:0.14em; text-transform:uppercase; color:var(--fg-muted); '
            'font-weight:700;">포인트</th>'
            '<th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px; '
            'letter-spacing:0.14em; text-transform:uppercase; color:var(--fg-muted); '
            'font-weight:700;">설명</th>'
            '<th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px; '
            'letter-spacing:0.14em; text-transform:uppercase; color:var(--fg-muted); '
            'font-weight:700;">추천 훈련</th>'
            '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
        )

    video_mb = comment.video_bytes / (1024 * 1024)
    footer_html = (
        '<div style="margin-top:1.2rem; padding-top:0.7rem; '
        'border-top:1px dashed var(--line); font-size:10.5px; '
        'color:var(--fg-faint); letter-spacing:0.08em; text-transform:uppercase;">'
        '모델 ' + _html.escape(comment.model) + ' · 영상 '
        + f"{video_mb:.2f}" + ' MB · 성공 코칭'
        '</div>'
    )
    card_fn("코칭", overall_html + str_html + imp_html, footer_html)


def _render_llm_comment(result: dict, is_success: bool) -> None:
    """LLM 코멘트 카드. 성공 판정이면 코칭(잘된 점/개선점), 실패면 IWF 원인 분석."""
    import html as _html

    def _fmt_sec(s: float) -> str:
        try:
            s = float(s)
        except (TypeError, ValueError):
            return "—"
        m = int(s // 60)
        sec = s - m * 60
        return f"{m:02d}:{sec:04.1f}"

    def _card(status_label: str, body_html: str, footer_html: str = "") -> None:
        st.markdown(
            f"""
<div class="report-card">
  <div class="report-head">
    <span class="kicker">AI 코멘트 리포트</span>
    <span class="status-tag">{status_label}</span>
  </div>
  <div class="report-body">
    {body_html}
    {footer_html}
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

    # 성공/실패 모두 Gemini 호출 — 성공이면 코칭, 실패면 IWF 원인 분석.
    # (job_id 별 세션 캐시로 rerun 시 재호출 방지)
    job_id = result.get("job_id") or "unknown"
    ss_key = f"llm_comment::{job_id}::{LLM_MODEL}"

    if ss_key not in st.session_state:
        spin = "AI 코칭 분석 중" if is_success else "AI 실패 원인 분석 중"
        try:
            with st.spinner(f"{spin} ({LLM_MODEL}) — 영상을 업로드해 분석"):
                comment = analyze_video(result, model=LLM_MODEL)
            st.session_state[ss_key] = ("ok", comment)
        except Exception as e:
            st.session_state[ss_key] = ("err", f"{type(e).__name__}: {e}")

    status, payload = st.session_state[ss_key]
    if status == "err":
        msg = _html.escape(payload)
        _card(
            "오류",
            f'<div class="sample"><span class="quote-mark">!</span>분석 실패 — {msg}</div>',
            '<div style="margin-top:0.8rem; font-size:11px; color:var(--fg-faint); '
            'letter-spacing:0.04em;">.env 의 GEMINI_API_KEY 가 비어있으면 키를 채워넣고 페이지를 새로고침 하세요.</div>',
        )
        return

    comment = payload

    # ── 성공 판정 → 코칭 카드 (잘된 점 + 개선점 + 드릴) ──
    if getattr(comment, "kind", "fail") == "coaching":
        _render_coaching_body(comment, _card, _html)
        return

    # ── 실패 판정 → IWF 원인 분석 카드 (이하 기존 로직) ──
    data = comment.data or {}
    seg = data.get("failure_segment") or {}
    reasons = data.get("reasons") or []

    # 상단 텍스트칸 — 실패 구간 (시간 + 설명)
    start_str = _fmt_sec(seg.get("start_sec"))
    end_str = _fmt_sec(seg.get("end_sec"))
    seg_desc = _html.escape(seg.get("description") or "(설명 없음)")
    segment_html = f"""
<div style="padding:0.9rem 1.1rem; border:1px solid var(--line);
            background:var(--bg); margin-bottom:1.1rem;">
  <div style="font-size:10.5px; letter-spacing:0.16em;
              text-transform:uppercase; color:var(--fg-muted);
              font-weight:700; margin-bottom:0.5rem;">
    실패 구간
  </div>
  <div style="font-size:18px; font-weight:800; color:var(--fg);
              font-family:ui-monospace,monospace; letter-spacing:-0.01em;
              margin-bottom:0.5rem;">
    {start_str} <span style="color:var(--fg-faint); margin:0 6px;">→</span> {end_str}
  </div>
  <div style="font-size:13px; color:var(--fg-muted); line-height:1.7;">
    {seg_desc}
  </div>
</div>
"""

    # 표 — 위반 사항
    if reasons:
        rows = []
        for r in reasons:
            rs = _html.escape(r.get("rule_section") or "—")
            summary = _html.escape(r.get("rule_summary") or "")
            evidence = _html.escape(r.get("video_evidence") or "")
            explanation = _html.escape(r.get("explanation") or "")
            rows.append(f"""
<tr>
  <td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line);
             font-family:ui-monospace,monospace; font-size:12px;
             font-weight:800; color:var(--fg); white-space:nowrap;
             vertical-align:top; width:1%;">
    {rs}
  </td>
  <td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line);
             font-size:12.5px; font-weight:700; color:var(--fg);
             vertical-align:top; min-width:160px;">
    {summary}
  </td>
  <td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line);
             font-size:12.5px; color:var(--fg-muted); line-height:1.65;
             vertical-align:top;">
    {evidence}
  </td>
  <td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line);
             font-size:12.5px; color:var(--fg-muted); line-height:1.65;
             vertical-align:top;">
    {explanation}
  </td>
</tr>""")
        table_html = f"""
<div style="font-size:10.5px; letter-spacing:0.16em;
            text-transform:uppercase; color:var(--fg-muted);
            font-weight:700; margin:0.3rem 0 0.6rem 0;">
  위반 사항 ({len(reasons)})
</div>
<table style="width:100%; border-collapse:collapse;
              border:1px solid var(--line); table-layout:auto;">
  <thead>
    <tr style="background:var(--bg);">
      <th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px;
                 letter-spacing:0.14em; text-transform:uppercase;
                 color:var(--fg-muted); font-weight:700; white-space:nowrap;">
        조항
      </th>
      <th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px;
                 letter-spacing:0.14em; text-transform:uppercase;
                 color:var(--fg-muted); font-weight:700;">
        요약
      </th>
      <th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px;
                 letter-spacing:0.14em; text-transform:uppercase;
                 color:var(--fg-muted); font-weight:700;">
        영상 근거
      </th>
      <th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px;
                 letter-spacing:0.14em; text-transform:uppercase;
                 color:var(--fg-muted); font-weight:700;">
        해설
      </th>
    </tr>
  </thead>
  <tbody>{''.join(rows)}</tbody>
</table>
"""
    else:
        table_html = (
            '<div style="font-size:13px; color:var(--fg-muted);">'
            'LLM 이 명확한 위반 조항을 찾지 못했습니다.</div>'
        )

    # ── 교정 방법 (corrections) — 성공 코칭처럼 실행 가능한 드릴 제시 ──
    corrections = data.get("corrections") or []
    corr_html = ""
    if corrections:
        crows = []
        for c in corrections:
            if isinstance(c, dict):
                cp = _html.escape(c.get("point") or "")
                cd = _html.escape(c.get("detail") or "")
                cdr = _html.escape(c.get("drill") or "")
            else:
                cp, cd, cdr = _html.escape(str(c)), "", ""
            crows.append(
                '<tr>'
                '<td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line); '
                'font-size:12.5px; font-weight:700; color:var(--fg); '
                'vertical-align:top; min-width:110px;">' + cp + '</td>'
                '<td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line); '
                'font-size:12.5px; color:var(--fg-muted); line-height:1.65; '
                'vertical-align:top;">' + cd + '</td>'
                '<td style="padding:0.7rem 0.8rem; border-top:1px solid var(--line); '
                'font-size:12.5px; color:var(--fg); line-height:1.6; '
                'vertical-align:top; min-width:130px;">'
                + cdr + '</td></tr>'
            )
        corr_html = (
            '<div style="font-size:10.5px; letter-spacing:0.16em; '
            'text-transform:uppercase; color:var(--fg-muted); font-weight:700; '
            'margin:1.3rem 0 0.6rem 0;">교정 방법 (' + str(len(corrections)) + ')</div>'
            '<table style="width:100%; border-collapse:collapse; '
            'border:1px solid var(--line); table-layout:auto;">'
            '<thead><tr style="background:var(--bg);">'
            '<th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px; '
            'letter-spacing:0.14em; text-transform:uppercase; color:var(--fg-muted); '
            'font-weight:700;">포인트</th>'
            '<th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px; '
            'letter-spacing:0.14em; text-transform:uppercase; color:var(--fg-muted); '
            'font-weight:700;">설명</th>'
            '<th style="padding:0.55rem 0.8rem; text-align:left; font-size:10px; '
            'letter-spacing:0.14em; text-transform:uppercase; color:var(--fg-muted); '
            'font-weight:700;">추천 훈련</th>'
            '</tr></thead><tbody>' + ''.join(crows) + '</tbody></table>'
        )

    # ── 다음 시도 조언 (사용자 체급/무게 반영) ──
    advice = data.get("next_attempt_advice") or ""
    advice_html = ""
    if advice:
        advice_html = (
            '<div style="margin-top:1.3rem; padding:0.9rem 1.1rem; '
            'background:var(--bg); border:1px solid var(--line); '
            'border-left:3px solid var(--fg);">'
            '<div style="font-size:10.5px; letter-spacing:0.16em; '
            'text-transform:uppercase; color:var(--fg-muted); font-weight:700; '
            'margin-bottom:0.4rem;">다음 시도 조언</div>'
            '<div style="font-size:13px; color:var(--fg); line-height:1.7;">'
            + _html.escape(advice) + '</div></div>'
        )

    cache_tag = " · 캐시 사용" if comment.cached else ""
    video_mb = comment.video_bytes / (1024 * 1024)
    footer_html = (
        '<div style="margin-top:1.2rem; padding-top:0.7rem; '
        'border-top:1px dashed var(--line); font-size:10.5px; '
        'color:var(--fg-faint); letter-spacing:0.08em; text-transform:uppercase;">'
        f"모델 {_html.escape(comment.model)} · 영상 {video_mb:.2f} MB{cache_tag}"
        '</div>'
    )
    _card("실패 분석",
          segment_html + table_html + corr_html + advice_html, footer_html)


# ============================================================
# Helpers — video duration / ffmpeg trim
# ============================================================
@st.cache_data(show_spinner=False)
def _probe_video(video_path: str,
                 n_thumbs: int = 16,
                 thumb_h: int = 48,
                 jpeg_quality: int = 55) -> dict:
    """
    Single-pass probe: open the video ONCE and return duration, dimensions,
    fps, AND the iPhone-style frame strip thumbnails — replacing the three
    separate cap.open calls the upload handler used to issue.

    Uses POS_FRAMES seek rather than sequential grab() because H.264's
    grab() still costs a full demux+decode per frame to keep decoder state
    in sync — for a 544-frame 1080p clip that's 5-15s of pure idle decode.
    16 seeks land on (or near) the nearest preceding keyframe and decode
    forward only ~1-2 frames each — way faster end-to-end.
    """
    import base64
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"fps": 0.0, "n_frames": 0, "w": 0, "h": 0,
                "duration": 0.0, "aspect": None, "strip_b64": []}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps if fps > 0 else 0.0
    aspect = (w / h) if (w > 0 and h > 0) else None

    strip: list[str] = []
    if total > 0 and w > 0 and h > 0:
        n_t = min(n_thumbs, total)
        if n_t == 1:
            indices = [total // 2]
        else:
            step = (total - 1) / (n_t - 1)
            indices = [int(round(i * step)) for i in range(n_t)]
        tw = max(1, int(round(w * thumb_h / h)))
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            fr = cv2.resize(fr, (tw, thumb_h),
                            interpolation=cv2.INTER_AREA)
            ok2, enc = cv2.imencode(
                ".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if ok2:
                strip.append(
                    base64.b64encode(enc.tobytes()).decode("ascii"))
    cap.release()
    return {"fps": fps, "n_frames": total, "w": w, "h": h,
            "duration": duration, "aspect": aspect, "strip_b64": strip}


def _trim_video(src: str, dst: str, start_s: float, end_s: float):
    """
    Trim src to [start_s, end_s] → dst (H.264 mp4, no audio).

    Note: -ss must come AFTER -i (output seek) for frame-accurate cutting.
    Input seek (-ss before -i) snaps to the nearest preceding keyframe,
    which can include up to a few seconds of unintended footage at the
    start. Output seek decodes from 0 and cuts exactly at the requested
    timestamp.
    """
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    duration = max(0.1, end_s - start_s)
    subprocess.run(
        [ffmpeg, "-y", "-i", src,
         "-ss", f"{start_s:.3f}",
         "-t", f"{duration:.3f}",
         "-c:v", "libx264", "-preset", "fast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-an",
         "-avoid_negative_ts", "make_zero",
         dst],
        check=True, capture_output=True,
    )


# ============================================================
# Helpers — static-serving preview (true range-loop video player)
# ============================================================
import shutil
import streamlit.components.v1 as components

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "static", "preview")
os.makedirs(STATIC_DIR, exist_ok=True)


def _publish_to_static(src_path: str, job_id: str) -> str:
    """
    Make the uploaded video reachable via Streamlit's static endpoint so the
    custom HTML5 <video> element can fetch it. Hardlink when the same volume
    permits (zero-copy), else fall back to a regular copy. Returns the URL
    path Streamlit serves it at. The extension is carried from the source
    file so browser MIME sniffing + <video> codec routing both work for
    webm/mkv/mov alongside mp4.
    """
    ext = os.path.splitext(src_path)[1].lower() or ".mp4"
    dst = os.path.join(STATIC_DIR, f"{job_id}{ext}")
    url = f"/app/static/preview/{job_id}{ext}"
    if os.path.exists(dst):
        return url
    try:
        os.link(src_path, dst)              # NTFS hardlink — same volume only
    except OSError:
        shutil.copyfile(src_path, dst)      # cross-volume fallback
    return url


def _video_with_trim_overlay(url: str,
                              duration: float,
                              start_s: float,
                              end_s: float,
                              strip_b64: list[str],
                              aspect: float | None = None,
                              assumed_col_width: int = 600,
                              committed_key: str = "clip_range_str"):
    """
    Instagram-story / iPhone-gallery style video clipper.

    Renders <video> + frame-strip trim rail with dual handles, stacked
    vertically: the rail sits FLUSH BELOW the video (no overlap on the
    video frame). Dragging a handle scrubs the video in real time; on
    release the [start_s, end_s] tuple is committed back to the hidden
    Streamlit text_input identified by `committed_key`, triggering a rerun
    so the rest of the app (analyze button, clip-length warning, ffmpeg
    trim) sees the new range.

    `aspect` = source video width/height. When supplied we size the iframe
    to that ratio (assuming the column is ~`assumed_col_width` wide) so no
    letterbox bars show.
    """
    if aspect and aspect > 0:
        v_height = int(round(assumed_col_width / aspect))
        # 세로(portrait) 영상은 높이가 과도하게 커져 미리보기가 길어지므로 더 낮게 cap.
        max_h = 460 if aspect < 1 else 720
        v_height = max(220, min(v_height, max_h))
    else:
        v_height = 380
    # Layout heights:  video + small gap + rail + breathing room.
    rail_h = 52
    gap = 6
    bottom_pad = 22  # leaves room for the floating time tooltip above the handle
    iframe_height = v_height + gap + rail_h + bottom_pad

    thumbs_html = "".join(
        f'<img class="ts-thumb" src="data:image/jpeg;base64,{b}">'
        for b in strip_b64
    )

    # Aria-label embedded in the hidden text_input so the iframe JS can find
    # it. Kept stable so we don't accidentally lose binding across reruns.
    aria_label = "__wl_clip_range__"

    components.html(
        f"""
<style>
  html, body {{
    margin: 0; padding: 0; background: transparent;
    font-family: 'Pretendard Variable', 'Pretendard', system-ui, sans-serif;
  }}
  .ts-shell {{
    position: relative;
    width: 100%;
    display: block;
  }}
  .ts-video-wrap {{
    position: relative;
    width: 100%;
    height: {v_height}px;
    background: #000;
    line-height: 0;     /* kill the 4px gap browsers leave under <video> */
  }}
  .ts-video {{
    width: 100%;
    height: 100%;
    display: block;
    background: #000;
    object-fit: contain;
  }}
  .ts-play-overlay {{
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    z-index: 5;
    cursor: pointer;
    background: transparent;
  }}
  .ts-rail {{
    position: relative;
    margin: {gap}px 14px 0 14px;
    height: {rail_h}px;
    z-index: 1;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
  }}
  .ts-thumbstrip {{
    display: flex;
    height: 100%;
    width: 100%;
    overflow: hidden;
    background: #f0f0ee;
    border: 1px solid var(--line, #d4d4d4);
  }}
  .ts-thumb {{
    flex: 1 1 0;
    min-width: 0;
    height: 100%;
    object-fit: cover;
    display: block;
    pointer-events: none;
  }}
  .ts-mask {{
    position: absolute;
    top: 0; bottom: 0;
    background: rgba(255, 255, 255, 0.72);
    pointer-events: none;
    transition: width 80ms linear, left 80ms linear;
  }}
  .ts-window {{
    position: absolute;
    top: -2px; bottom: -2px;
    border-top: 2px solid #0a0a0a;
    border-bottom: 2px solid #0a0a0a;
    pointer-events: none;
    box-sizing: border-box;
  }}
  .ts-handle {{
    position: absolute;
    top: -2px; bottom: -2px;
    width: 14px;
    background: #0a0a0a;
    cursor: ew-resize;
    z-index: 20;
    display: flex; align-items: center; justify-content: center;
    touch-action: none;
  }}
  .ts-handle::after {{
    content: "";
    width: 2px; height: 18px;
    background: #fff;
  }}
  .ts-handle.ts-l {{ transform: translateX(-100%); }}
  .ts-time {{
    position: absolute;
    bottom: calc(100% + 6px);
    background: #0a0a0a;
    color: #fff;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: -0.01em;
    line-height: 1;
    pointer-events: none;
    transform: translateX(-50%);
    white-space: nowrap;
  }}
</style>
<div class="ts-shell" id="ts-shell">
  <div class="ts-video-wrap">
    <video id="ts-video" class="ts-video"
           autoplay muted playsinline preload="auto"
           style="height: {v_height}px;"></video>
    <div class="ts-play-overlay" id="ts-play"></div>
  </div>
  <div class="ts-rail" id="ts-rail">
    <div class="ts-thumbstrip">{thumbs_html}</div>
    <div class="ts-mask" id="ts-mask-l" style="left:0; width:0;"></div>
    <div class="ts-mask" id="ts-mask-r" style="right:0; width:0;"></div>
    <div class="ts-window" id="ts-window"></div>
    <div class="ts-handle ts-l" id="ts-handle-l"></div>
    <div class="ts-handle"      id="ts-handle-r"></div>
    <div class="ts-time" id="ts-time-l" style="display:none;"></div>
    <div class="ts-time" id="ts-time-r" style="display:none;"></div>
  </div>
</div>
<script>
(function() {{
  const duration = {duration};
  let startS = {start_s};
  let endS   = {end_s};
  const MIN_GAP = 0.3;

  const v      = document.getElementById('ts-video');
  const rail   = document.getElementById('ts-rail');
  const maskL  = document.getElementById('ts-mask-l');
  const maskR  = document.getElementById('ts-mask-r');
  const win    = document.getElementById('ts-window');
  const hL     = document.getElementById('ts-handle-l');
  const hR     = document.getElementById('ts-handle-r');
  const timeL  = document.getElementById('ts-time-l');
  const timeR  = document.getElementById('ts-time-r');
  const playOl = document.getElementById('ts-play');

  // components.html runs inside a srcdoc iframe; relative URLs can't
  // resolve there. Bind the video src to the parent's origin explicitly.
  let origin = "";
  try {{ origin = window.parent.location.origin; }} catch (e) {{}}
  v.src = origin + "{url}";

  function fmt(t) {{
    if (!isFinite(t) || t < 0) t = 0;
    const m = Math.floor(t / 60);
    const s = Math.floor(t % 60);
    return m + ':' + (s < 10 ? '0' : '') + s;
  }}

  function pct(t) {{ return (t / Math.max(duration, 0.001)) * 100; }}

  function paint() {{
    const sP = pct(startS), eP = pct(endS);
    maskL.style.width = sP + '%';
    maskR.style.width = (100 - eP) + '%';
    win.style.left  = sP + '%';
    win.style.width = (eP - sP) + '%';
    hL.style.left = sP + '%';
    hR.style.left = eP + '%';
    timeL.style.left = sP + '%';
    timeR.style.left = eP + '%';
    timeL.textContent = fmt(startS);
    timeR.textContent = fmt(endS);
  }}

  function clampSeek(t) {{
    if (t < startS - 0.05 || t >= endS - 0.03) {{
      try {{ v.currentTime = startS; }} catch (e) {{}}
    }}
  }}

  v.addEventListener('loadedmetadata', () => {{
    try {{ v.currentTime = startS; }} catch (e) {{}}
    paint();
    v.play().catch(() => {{}});
  }});
  v.addEventListener('timeupdate', () => {{ clampSeek(v.currentTime); }});
  v.addEventListener('ended', () => {{
    try {{ v.currentTime = startS; }} catch (e) {{}}
    v.play().catch(() => {{}});
  }});

  // Click anywhere on the video (but not on the rail) to toggle play.
  playOl.addEventListener('click', () => {{
    if (v.paused) v.play().catch(() => {{}}); else v.pause();
  }});

  // ── Commit start/end back to Streamlit's hidden text_input ──
  // The aria-label match is the contract between this JS and the Python
  // side; both halves must agree on the string. Streamlit's text_input
  // only commits to session_state on Enter or blur, and synthetic blur
  // on an offscreen-hidden input doesn't reliably fire — so we focus,
  // set value via the React-aware native setter, dispatch input, AND
  // synthesize an Enter keydown (which Streamlit treats as "commit now").
  function commit() {{
    let parentDoc, parentWin;
    try {{
      parentDoc = window.parent.document;
      parentWin = window.parent;
    }} catch (e) {{ return; }}
    const inp = parentDoc.querySelector(
      'input[aria-label="{aria_label}"]'
    );
    if (!inp) return;
    const nextVal = startS.toFixed(2) + ',' + endS.toFixed(2);
    if (inp.value === nextVal) return;

    const setter = Object.getOwnPropertyDescriptor(
      parentWin.HTMLInputElement.prototype, 'value'
    ).set;
    try {{ inp.focus({{preventScroll: true}}); }} catch (e) {{}}
    setter.call(inp, nextVal);
    inp.dispatchEvent(new Event('input',  {{ bubbles: true }}));
    inp.dispatchEvent(new Event('change', {{ bubbles: true }}));
    inp.dispatchEvent(new parentWin.KeyboardEvent('keydown', {{
      key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true,
    }}));
    inp.dispatchEvent(new parentWin.KeyboardEvent('keyup', {{
      key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true,
    }}));
    try {{ inp.blur(); }} catch (e) {{}}
  }}

  // ── Drag handling ─────────────────────────────────────────
  let dragging = null;            // 'L' | 'R' | null
  let pointerId = null;

  function tFromX(clientX) {{
    const r = rail.getBoundingClientRect();
    const x = Math.max(0, Math.min(r.width, clientX - r.left));
    return (x / r.width) * duration;
  }}

  function onDown(side, ev) {{
    dragging = side;
    pointerId = ev.pointerId;
    ev.preventDefault();
    if (side === 'L') timeL.style.display = 'block';
    else              timeR.style.display = 'block';
    v.pause();
    (side === 'L' ? hL : hR).setPointerCapture(ev.pointerId);
  }}

  function onMove(ev) {{
    if (dragging === null) return;
    const t = tFromX(ev.clientX);
    if (dragging === 'L') {{
      startS = Math.max(0, Math.min(t, endS - MIN_GAP));
      try {{ v.currentTime = startS; }} catch (e) {{}}
    }} else {{
      endS = Math.min(duration, Math.max(t, startS + MIN_GAP));
      try {{ v.currentTime = Math.max(startS, endS - 0.05); }} catch (e) {{}}
    }}
    paint();
  }}

  function onUp(ev) {{
    if (dragging === null) return;
    dragging = null;
    pointerId = null;
    timeL.style.display = 'none';
    timeR.style.display = 'none';
    commit();
    try {{ v.currentTime = startS; }} catch (e) {{}}
    v.play().catch(() => {{}});
  }}

  hL.addEventListener('pointerdown', (ev) => onDown('L', ev));
  hR.addEventListener('pointerdown', (ev) => onDown('R', ev));
  // Listen on window so the drag continues even if the pointer leaves the
  // handle's bounding box (which happens easily during a fast drag).
  window.addEventListener('pointermove',   onMove);
  window.addEventListener('pointerup',     onUp);
  window.addEventListener('pointercancel', onUp);

  paint();
}})();
</script>
        """,
        height=iframe_height,
    )


def _render_barbell_trajectory(barbell_csv_path: str,
                               duration_s: float | None = None):
    """
    Time-series barbell trajectory (y-height inverted, plus side-to-side x
    drift). Pure B&W to match the project's design language. Centered on
    the L/R midpoint so it's robust to one side dropping out for a frame.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    df = pd.read_csv(barbell_csv_path)
    if df.empty:
        st.markdown(
            '<div class="mesh-card">'
            '<div class="mesh-title">바벨 궤적</div>'
            '<div class="mesh-note">데이터 없음</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    df = df[df["visible"] > 0]
    if df.empty:
        st.markdown(
            '<div class="mesh-card">'
            '<div class="mesh-title">바벨 궤적</div>'
            '<div class="mesh-note">유효 프레임 없음</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    mid = (df.groupby("frame_idx")
             .agg(x=("x", "mean"), y=("y", "mean"))
             .reset_index()
             .sort_values("frame_idx"))

    frames = mid["frame_idx"].to_numpy()
    n_frames_total = int(frames.max()) + 1 if len(frames) else 1
    if duration_s and duration_s > 0:
        t = frames / max(n_frames_total - 1, 1) * duration_s
        xlabel = "TIME (s)"
    else:
        t = frames
        xlabel = "FRAME"

    # invert image-y so "up" = up on screen
    y = -mid["y"].to_numpy()

    # HEIGHT: 0~1 normalised
    def _norm(arr):
        lo, hi = float(arr.min()), float(arr.max())
        return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
    y_n = _norm(y)

    # VERTICAL VELOCITY: signed, normalised by its own peak magnitude.
    # 역도 코칭에서 bar speed 가 가장 핵심 — 1st pull / 2nd pull / catch
    # 시점이 velocity 곡선의 peak / zero-crossing 으로 드러남.
    if len(t) >= 2:
        v = np.gradient(y, t)
    else:
        v = np.zeros_like(y)
    v_peak = float(np.abs(v).max()) if len(v) else 0.0
    v_n = v / v_peak if v_peak > 1e-6 else np.zeros_like(v)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Pretendard", "Segoe UI", "Arial"],
        "font.weight": "700",
        "axes.edgecolor": "#0a0a0a",
        "axes.labelcolor": "#0a0a0a",
        "xtick.color": "#0a0a0a",
        "ytick.color": "#0a0a0a",
    })
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # velocity 의 0 기준선
    ax.axhline(0.0, color="#0a0a0a", linewidth=0.6, alpha=0.25)

    ax.plot(t, y_n, color="#0a0a0a", linewidth=2.2, label="HEIGHT")
    ax.plot(t, v_n, color="#0a0a0a", linewidth=1.1,
            linestyle="--", alpha=0.65, label="VERTICAL VELOCITY")

    # ── 주요 국면 마커 (관찰 기반 휴리스틱) ──
    # 상승 속도 최대 ≈ 2nd pull power, 최고 높이 ≈ catch/turnover 정점.
    # 정확한 1st/2nd pull 경계(무릎 위치)는 높이만으론 못 나누므로 핵심 2점만 표시.
    try:
        if len(t) >= 3:
            iv = int(np.argmax(v))
            ih = int(np.argmax(y))
            seen_x = []
            for idx, lab in [(iv, "2nd PULL"), (ih, "CATCH")]:
                if not (0 <= idx < len(t)):
                    continue
                tx = float(t[idx])
                if any(abs(tx - sx) < 1e-6 for sx in seen_x):
                    continue
                seen_x.append(tx)
                ax.axvline(tx, color="#0a0a0a", linewidth=0.8,
                           linestyle=":", alpha=0.5)
                ax.text(tx, 1.16, lab, ha="center", va="bottom",
                        fontsize=7.5, fontweight=700, color="#0a0a0a")
            edges = sorted(seen_x)
            if edges:
                ax.axvspan(float(t[0]), edges[0], color="#0a0a0a", alpha=0.03)
                ax.axvspan(edges[-1], float(t[-1]), color="#0a0a0a", alpha=0.05)
    except Exception:
        pass

    ax.set_xlabel(xlabel, fontsize=9, labelpad=8, fontweight=700)
    ax.set_ylabel("NORMALISED  (HEIGHT 0…1,  VELOCITY ±1)",
                  fontsize=9, labelpad=8, fontweight=700)
    ax.tick_params(labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(1.2)

    leg = ax.legend(loc="upper left", frameon=False, fontsize=8,
                    handlelength=2.4)
    for text in leg.get_texts():
        text.set_fontweight(700)

    ax.grid(True, axis="y", color="#0a0a0a", alpha=0.08, linewidth=0.6)
    ax.set_ylim(-1.18, 1.32)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _build_share_card(result: dict, comment=None) -> bytes:
    """판정 + 메타 + 궤적 + AI 분석(코칭/실패) 전체를 담은 공유용 PNG 1장 (B&W, 세로).
    comment(LLMComment) 가 있으면 그 data 를 카드 하단에 풀어 싣고, 높이를 동적으로 늘린다."""
    import io
    import textwrap
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    verdict = result.get("verdict") or {}
    is_success = verdict.get("verdict_idx") == 1
    prob = (verdict.get("prob_success") if is_success
            else verdict.get("prob_fail")) or 0.0
    meta = result.get("metadata") or {}
    label = "GOOD LIFT · 성공" if is_success else "NO LIFT · 실패"
    mark = "✓" if is_success else "✕"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Malgun Gothic", "Pretendard", "Apple SD Gothic Neo",
                            "Segoe UI", "Arial"],
        "axes.unicode_minus": False,
    })

    # ── AI 분석을 (제목, [(level, text)...]) 섹션으로 — 카드 하단에 풀어 싣는다 ──
    # WRAP = 카드 폭 안에서 줄바꿈할 글자 수(한글 기준).
    # 너무 크면 우측이 잘리고, 너무 작으면 좌측으로 치우친다. 40 이 카드 폭에 적당.
    WRAP = 40
    def _wrap(s):
        return textwrap.wrap(str(s).strip().replace("\n", " "), WRAP) or [""]
    data = (comment.data if comment is not None else None) or {}
    kind = getattr(comment, "kind", None) if comment is not None else None
    sections = []
    if kind == "coaching":
        if data.get("overall"):
            sections.append(("총평", [("p", w) for w in _wrap(data["overall"])]))
        if data.get("strengths"):
            it = []
            for s in data["strengths"]:
                ws = _wrap(s); it.append(("b", "• " + ws[0]))
                it += [("c", "  " + w) for w in ws[1:]]
            sections.append(("잘된 점", it))
        if data.get("improvements"):
            it = []
            for m in data["improvements"]:
                if not isinstance(m, dict):
                    it += [("b", "• " + w) for w in _wrap(m)]; continue
                pw = _wrap(m.get("point", ""))
                if pw:
                    it.append(("b", "• " + pw[0])); it += [("c", "  " + w) for w in pw[1:]]
                if m.get("drill"):
                    for i, w in enumerate(_wrap(m["drill"])):
                        it.append(("d", "  · 훈련: " + w if i == 0 else "     " + w))
            sections.append(("개선 포인트", it))
    elif kind == "fail":
        seg = data.get("failure_segment") or {}
        if seg.get("description"):
            sections.append(("실패 원인", [("p", w) for w in _wrap(seg["description"])]))
        if data.get("reasons"):
            it = []
            for r in (data["reasons"] or [])[:3]:
                rs = r.get("rule_section", "") if isinstance(r, dict) else ""
                rsum = r.get("rule_summary", "") if isinstance(r, dict) else str(r)
                ws = _wrap((rs + " — " + rsum).strip(" —"))
                it.append(("b", "• " + ws[0])); it += [("c", "  " + w) for w in ws[1:]]
            sections.append(("위반 규정", it))
        if data.get("corrections"):
            it = []
            for c in data["corrections"]:
                if not isinstance(c, dict):
                    it += [("b", "• " + w) for w in _wrap(c)]; continue
                pw = _wrap(c.get("point", ""))
                if pw:
                    it.append(("b", "• " + pw[0])); it += [("c", "  " + w) for w in pw[1:]]
                if c.get("drill"):
                    for i, w in enumerate(_wrap(c["drill"])):
                        it.append(("d", "  · 훈련: " + w if i == 0 else "     " + w))
            sections.append(("교정 방법", it))
        if data.get("next_attempt_advice"):
            sections.append(("다음 시도", [("p", w) for w in _wrap(data["next_attempt_advice"])]))

    # ── figure 높이 동적 (inch) ──
    LINE_H, TITLE_H, GAP, TOP_H = 0.205, 0.30, 0.14, 7.7
    body_h = sum(TITLE_H + len(items) * LINE_H + GAP for _, items in sections)
    if sections:
        body_h += 0.3
    H, W = TOP_H + body_h + 0.5, 6.6
    fig = plt.figure(figsize=(W, H), dpi=130)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.add_patch(plt.Rectangle((0.025, 0.012), 0.95, 0.976, transform=ax.transAxes,
                               fill=False, edgecolor="#0a0a0a", linewidth=1.4))

    def yf(inch):
        return 1.0 - inch / H

    def T(x, inch, s, **kw):
        ax.text(x, yf(inch), s, transform=ax.transAxes, **kw)

    def hline(inch):
        ax.plot([0.08, 0.92], [yf(inch), yf(inch)], transform=ax.transAxes,
                color="#d4d4d4", linewidth=0.8)

    # 헤더 / 판정
    T(0.5, 0.52, "JERK5 REFEREE", ha="center", va="center", fontsize=12, fontweight=800, color="#0a0a0a")
    T(0.5, 0.83, "AI WEIGHTLIFTING REFEREE", ha="center", va="center", fontsize=7.5, color="#6e6e6e")
    hline(1.06)
    T(0.5, 2.0, mark, ha="center", va="center", fontsize=54, fontweight=800,
      color="#0a0a0a", fontfamily="DejaVu Sans")
    T(0.5, 3.05, label, ha="center", va="center", fontsize=22, fontweight=800, color="#0a0a0a")
    T(0.5, 3.55, f"모델 확신도 · {prob * 100:.1f}%", ha="center", va="center", fontsize=11, color="#6e6e6e")
    hline(3.95)
    # 메타 (2열 3행)
    rows = [
        ("종목", result.get("lift_label") or "-"),
        ("시도 무게", (f"{float(meta['attempt_weight_kg']):.1f} kg"
                    if meta.get("attempt_weight_kg") is not None else "-")),
        ("체급", (f"{meta.get('weight_class')} kg" if meta.get("weight_class") else "-")),
        ("성별", meta.get("gender") or "-"),
        ("연령대", meta.get("age_group") or "-"),
        ("캡션", (meta.get("caption") or "-")[:16]),
    ]
    for i, (k, v) in enumerate(rows):
        x = 0.13 + (i % 2) * 0.42
        yi = 4.35 + (i // 2) * 0.62
        T(x, yi, k, ha="left", va="center", fontsize=8, color="#b0b0b0", fontweight=700)
        T(x, yi + 0.27, str(v), ha="left", va="center", fontsize=12, color="#0a0a0a", fontweight=700)
    # 궤적
    try:
        bcsv = (result.get("paths") or {}).get("barbell_csv")
        if bcsv and os.path.exists(bcsv):
            df = pd.read_csv(bcsv); df = df[df["visible"] > 0]
            if not df.empty:
                mid = (df.groupby("frame_idx").agg(y=("y", "mean"))
                       .reset_index().sort_values("frame_idx"))
                yy = -mid["y"].to_numpy(); lo, hi = float(yy.min()), float(yy.max())
                yn = (yy - lo) / (hi - lo) if hi > lo else np.zeros_like(yy)
                xx = np.linspace(0.0, 1.0, len(yn))
                T(0.13, 6.15, "바벨 높이 궤적", ha="left", va="bottom", fontsize=8, color="#6e6e6e", fontweight=700)
                ax2 = fig.add_axes([0.14, yf(7.5), 0.72, 1.2 / H])
                ax2.plot(xx, yn, color="#0a0a0a", linewidth=2.0)
                ax2.set_facecolor("#ffffff"); ax2.set_ylim(-0.05, 1.08)
                ax2.set_xticks([]); ax2.set_yticks([])
                for sp in ("top", "right"):
                    ax2.spines[sp].set_visible(False)
                for sp in ("left", "bottom"):
                    ax2.spines[sp].set_color("#0a0a0a")
    except Exception:
        pass

    # ── AI 분석 본문 (TOP_H 부터, 위→아래) ──
    y = TOP_H + 0.15
    for title, items in sections:
        T(0.09, y, title, ha="left", va="top", fontsize=11, fontweight=800, color="#0a0a0a")
        y += TITLE_H
        for level, text in items:
            if level == "p":
                col, fs, x = "#3a3a3a", 9.5, 0.10
            elif level == "b":
                col, fs, x = "#0a0a0a", 9.5, 0.11
            elif level == "d":
                col, fs, x = "#6e6e6e", 9.0, 0.11
            else:
                col, fs, x = "#3a3a3a", 9.0, 0.11
            T(x, y, text, ha="left", va="top", fontsize=fs, color=col)
            y += LINE_H
        y += GAP

    if comment is not None:
        T(0.5, H - 0.26, f"AI 분석 · {getattr(comment, 'model', '')}",
          ha="center", va="center", fontsize=7.5, color="#b0b0b0")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#ffffff", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()






# ============================================================
# Hero — bento 2-col: title (left) + status (right)
# ============================================================
# Top nav (sticky) — minimal anchor links to main sections
st.markdown(
    """
<nav class="top-nav">
  <span class="brand">JERK5 REFEREE</span>
  <span class="nav-links">
    <a href="#sec-upload">업로드</a>
    <a href="#sec-result">결과</a>
    <a href="#sec-briefing">AI 브리핑</a>
  </span>
</nav>
    """,
    unsafe_allow_html=True,
)

# Hero — title-led with a slim right-side fact column (no labeled status grid)
st.markdown(
    """
<div class="hero-grid">
  <div class="hero-left">
    <div class="hero-meta">
      AI 역도 심판 <span class="dash">·</span>
      영상 한 편으로 자동 판정
    </div>
    <div class="hero-title">Olympic Weightlifting<span class="subline">3D Vision AI Referee</span></div>
    <div class="hero-sub">
      사용자의 영상을 올리면, 인공지능이 자세와 바벨 궤적을 분석해<br/>
      <b>성공 / 실패</b>를 판정하고 오버레이 영상과 함께 결과를 보여줍니다.
    </div>
    <div class="hero-tag-row">
      <span class="tag"><span class="dot"></span>인상 (Snatch)</span>
      <span class="tag"><span class="dot"></span>용상 (Clean &amp; Jerk)</span>
      <span class="tag">Pose Detection</span>
    </div>
  </div>
  <div class="hero-right">
    <div class="status-row">
      <span class="status-k">상태</span>
      <span class="status-v"><span class="ok">분석 가능</span></span>
    </div>
    <div class="status-row">
      <span class="status-k">지원 종목</span>
      <span class="status-v">인상 · 용상</span>
    </div>
    <div class="status-row">
      <span class="status-k">권장 영상</span>
      <span class="status-v muted">정면 · 5~10초</span>
    </div>
    <div class="status-row">
      <span class="status-k">분석 시간</span>
      <span class="status-v muted">약 1~2분</span>
    </div>
    <div class="status-row">
      <span class="status-k">결과</span>
      <span class="status-v muted">판정 · 오버레이 · 3D 자세</span>
    </div>
  </div>
</div>

<div class="pipeline-strip">
  <div class="pipeline-step">
    <div class="num">01</div>
    <div class="name">POSE DETECTION</div>
    <div class="sub">프레임마다 17개 관절을 정밀 추적</div>
  </div>
  <div class="pipeline-step">
    <div class="num">02</div>
    <div class="name">3D RECONSTRUCTION</div>
    <div class="sub">정면 영상에서 깊이까지 입체 복원</div>
  </div>
  <div class="pipeline-step">
    <div class="num">03</div>
    <div class="name">BARBELL TRACKING</div>
    <div class="sub">양쪽 원판 중심의 시간별 궤적 산출</div>
  </div>
  <div class="pipeline-step">
    <div class="num">04</div>
    <div class="name">FINAL VERDICT</div>
    <div class="sub">IWF 규정 기준 성공·실패 및 원인 분석</div>
  </div>
</div>

<div class="guidelines-card">
  <div class="kicker">촬영 가이드라인 / 권장 사양</div>
  <div class="guidelines-grid">
    <div class="g-item">
      <div class="g-key">각도</div>
      <div class="g-val">사용자 정면, 삼각대 고정. 흔들림 금지.</div>
    </div>
    <div class="g-item">
      <div class="g-key">거리</div>
      <div class="g-val">전신 + 바벨 + lockout 머리 위까지 한 프레임 안에.</div>
    </div>
    <div class="g-item">
      <div class="g-key">해상도 / fps</div>
      <div class="g-val">1080p 60fps 권장, 최소 720p 30fps.</div>
    </div>
    <div class="g-item">
      <div class="g-key">Clipping 기준</div>
      <div class="g-val">lift-off 직전 ~ 바벨 땅에 닿은 직후.</div>
    </div>
    <div class="g-item">
      <div class="g-key">포맷</div>
      <div class="g-val">mp4, 50MB 이하 권장.</div>
    </div>
    <div class="g-item">
      <div class="g-key">인물</div>
      <div class="g-val">분석 대상 사용자 한 명만. 코치 / 심판이 가리지 않게.</div>
    </div>
  </div>
</div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# NLF prewarm — 헤더(위)는 먼저 보여주고, 엔진 적재는 본문 자리에서 로딩 카드로.
# 부팅 후 첫 세션 1회만 NLF cold-start(TorchScript 프로파일링 + cudnn autotune)를
# 치른다. @st.cache_resource 라 프로세스당 1회 → 이후 세션/분석은 즉시 warm.
# session_state 플래그로 같은 세션의 rerun 깜빡임을 막는다(캐시 히트 시 즉시 통과).
# ============================================================
if "_nlf_warmed" not in st.session_state:
    _warm_slot = st.empty()
    with _warm_slot.container():
        st.markdown(
            """
<div class="warmup-card">
  <div class="warmup-head">
    <span class="wl-spinner lg"></span>
    <span class="warmup-title">AI 엔진 준비 중</span>
  </div>
  <div class="warmup-sub">
    NLF 3D 추론 엔진을 GPU 에 적재하고 예열하는 중입니다.<br>
    최초 1회만 진행되며 약 1~3분 소요됩니다 — 완료되면 업로드 화면이 자동으로 나타납니다.
  </div>
  <div class="warmup-bar"></div>
  <div class="warmup-tags">
    3D 자세 추론 엔진 · GPU 적재 · 최초 1회 예열
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
    st.session_state._nlf_warmed = _prewarm_nlf(DEVICE)
    _warm_slot.empty()


# ============================================================
# 01 — Upload  |  02 — Metadata
# ============================================================
# Wider video column on the left so the clip preview + slider + frame strip
# get the visual weight, while the metadata form stays compact on the right.
left, right = st.columns([1.6, 1], gap="large")

with left:
    st.markdown('<a class="sec-anchor" id="sec-upload"></a>', unsafe_allow_html=True)
    eyebrow("01", "영상 업로드")

    uploaded_file = st.file_uploader(
        "영상 업로드",
        type=["mp4", "mov", "mkv", "webm", "MP4"],
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        # CRITICAL: Streamlit returns the same UploadedFile object on every
        # rerun until the user uploads a different file. Without gating the
        # heavy work (file save + probe + clip-range reset) on a real
        # file-change, dragging the trim handle (which triggers a rerun)
        # would re-save the file under a NEW job_id, re-probe, and wipe
        # the user's clip range back to full-length. file_id is stable per
        # upload; fall back to name+size for older Streamlit.
        file_id = (getattr(uploaded_file, "file_id", None)
                   or f"{uploaded_file.name}::{uploaded_file.size}")
        if st.session_state.get("__upload_id__") != file_id:
            job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            job_dir = os.path.join(STORAGE_DIR, job_id)
            os.makedirs(job_dir, exist_ok=True)
            # Preserve the original extension so downstream tools (HTML5 <video>,
            # ffmpeg, OpenCV) get accurate format hints. Fallback to mp4 if the
            # uploader doesn't expose .name (older Streamlit).
            ext = (os.path.splitext(uploaded_file.name or "")[1].lower()
                   or ".mp4")
            save_path = os.path.join(job_dir, f"input{ext}")
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state["__upload_id__"] = file_id
            st.session_state.uploaded_path = save_path
            st.session_state.job_id = job_id
            st.session_state.result = None
            # One-pass probe — duration / dimensions / 16-frame thumbnail
            # strip extracted in a single cap.open cycle.
            meta = _probe_video(save_path)
            st.session_state.video_duration = meta["duration"]
            st.session_state.video_aspect   = meta["aspect"]
            # Reset clip range so the new upload starts at full-length.
            d0 = round(meta["duration"], 1) if meta["duration"] else 0.0
            st.session_state.clip_range_str = f"0.00,{d0:.2f}"
            # Publish to /app/static/ so the custom <video> player fetches it
            st.session_state.static_url = _publish_to_static(save_path, job_id)

    upload_path = st.session_state.uploaded_path
    duration = st.session_state.video_duration or 0.0

    if upload_path:
        # ── Section 02: Clipping ──
        eyebrow("02", "클리핑")
        if duration > 0:
            d_round = round(duration, 1)

            # Hidden text_input that serves as the value carrier between the
            # in-iframe drag handles and Streamlit's session_state. The
            # overlay JS finds this input via its aria-label, writes the
            # committed "start,end" string, and dispatches input/blur events
            # to trigger a rerun.
            default_range_str = f"0.00,{d_round:.2f}"
            # key 가 있는 위젯이라 session_state 로만 초기화한다. value= 까지 주면
            # 업로드 핸들러가 st.session_state.clip_range_str 를 직접 set 하므로
            # "default value + Session State API 동시 설정" 경고가 뜬다.
            st.session_state.setdefault("clip_range_str", default_range_str)
            clip_range_str = st.text_input(
                "__wl_clip_range__",
                key="clip_range_str",
                label_visibility="collapsed",
            )
            try:
                a, b = clip_range_str.split(",")
                start_s = max(0.0, float(a))
                end_s   = min(d_round, float(b))
                if end_s <= start_s:
                    start_s, end_s = 0.0, d_round
            except Exception:
                start_s, end_s = 0.0, d_round
            # Mirror into the tuple key the analysis submit path reads.
            st.session_state.clip_range = (start_s, end_s)

            length = end_s - start_s
            is_full = (start_s <= 0.05) and (end_s >= duration - 0.05)

            static_url = st.session_state.get("static_url")
            if not static_url:
                static_url = _publish_to_static(upload_path,
                                                st.session_state.job_id)
                st.session_state.static_url = static_url

            meta = _probe_video(upload_path)
            _video_with_trim_overlay(
                static_url,
                duration=d_round,
                start_s=start_s,
                end_s=end_s,
                strip_b64=meta["strip_b64"],
                aspect=st.session_state.get("video_aspect"),
            )

            st.markdown(
                f"""
<div style="display:flex; gap:1.4rem; align-items:baseline;
            font-size:12.5px; color:var(--fg);
            padding: 0.6rem 0 0.4rem 0;">
  <div><span style="color:var(--fg-faint); font-size:10.5px;
                    letter-spacing:0.12em; text-transform:uppercase;
                    margin-right:6px;">시작</span>{_fmt_mmss(start_s)}</div>
  <div><span style="color:var(--fg-faint); font-size:10.5px;
                    letter-spacing:0.12em; text-transform:uppercase;
                    margin-right:6px;">끝</span>{_fmt_mmss(end_s)}</div>
  <div><span style="color:var(--fg-faint); font-size:10.5px;
                    letter-spacing:0.12em; text-transform:uppercase;
                    margin-right:6px;">길이</span>{_fmt_mmss(length)}</div>
</div>
                """,
                unsafe_allow_html=True,
            )

            if length < 1.0:
                st.warning("클립 길이가 너무 짧습니다 — 최소 1초 이상 권장")
            elif is_full:
                st.caption("전체 영상을 분석합니다. 영상 위 손잡이를 움직이면 구간을 자를 수 있습니다.")
            else:
                st.caption(
                    "영상 위 손잡이를 드래그하면 선택한 구간만 즉시 반복 재생됩니다. "
                    "확인 후 오른쪽 폼에서 분석 시작."
                )
        else:
            # duration probe failed — fall back to st.video
            st.video(upload_path)

with right:
    st.markdown('<a class="sec-anchor" id="sec-metadata"></a>',
                unsafe_allow_html=True)
    eyebrow("03", "시도 정보")

    with st.form("metadata_form", clear_on_submit=False):
        lift_type_label = st.radio(
            "종목",
            options=[("snatch", "인상 (Snatch)"),
                     ("clean_jerk", "용상 (Clean & Jerk)")],
            format_func=lambda x: x[1],
            horizontal=True,
        )
        lift_type = lift_type_label[0]

        attempt_weight = st.number_input(
            "시도 무게 (kg)",
            min_value=20.0, max_value=300.0, value=80.0, step=2.5,
            format="%.1f",
        )

        c1, c2 = st.columns(2)
        with c1:
            gender = st.radio("성별", options=["남자", "여자"], horizontal=True)
        with c2:
            age_group = st.radio(
                "연령대", options=["청소년", "일반"], horizontal=True,
            )

        weight_classes = (WEIGHT_CLASSES_MEN if gender == "남자"
                          else WEIGHT_CLASSES_WOMEN)
        weight_class = st.selectbox(
            "체급 (kg)", options=weight_classes,
            index=len(weight_classes) // 2,
        )

        caption = st.text_input(
            "캡션 (선택)", placeholder="예: 컨디션 / 동작 메모…", max_chars=120,
        )

        submitted = st.form_submit_button(
            "분석 시작",
            type="primary",
            use_container_width=True,
            icon=":material/play_arrow:",
        )

    # Stable scroll target — placed right under the form so that scrolling
    # to it puts the analysis section at the top of the viewport before
    # _run_with_progress even starts rendering. The actual analysis anchor
    # `#sec-analyze` only exists during/after the pipeline run.
    st.markdown('<a class="sec-anchor" id="below-form"></a>',
                unsafe_allow_html=True)

    # (Recording guidelines now live in the always-open card above the
    # upload section — see hero block.)


# Client-side click → scroll. Streamlit's server-rerun roundtrip is ~200ms
# to a few seconds, so any scroll script that runs AFTER submit re-render
# feels laggy. Instead, attach a delegated click listener on the parent
# document body *once* per browser session — it fires the instant the user
# presses 분석 시작, before Streamlit even sends the rerun message.
components.html(
    """
<script>
  (function () {
    const win = window.parent;
    const doc = win.document;
    if (doc.body.dataset.wlScrollHandler === '1') return;
    doc.body.dataset.wlScrollHandler = '1';
    doc.body.addEventListener('click', (e) => {
      const btn = e.target.closest('button');
      if (!btn) return;
      const txt = (btn.textContent || '').trim();
      if (txt.indexOf('분석 시작') === -1) return;
      // Defer one frame so the smooth-scroll starts after the click
      // handler returns control to the browser.
      requestAnimationFrame(() => {
        const target = doc.getElementById('below-form')
                    || doc.getElementById('sec-analyze');
        if (target) {
          target.scrollIntoView({behavior: 'smooth', block: 'start'});
        }
      });
    }, true);
  })();
</script>
    """,
    height=0,
)


# ============================================================
# Pipeline runner
# ============================================================
# 1단계(판정) rail — mesh 는 2단계(심화 분석)로 분리되어 여기 없음.
_STAGE_RAIL = [
    ("decode",   "01", "영상 불러오기"),
    ("skeleton", "02", "3D 자세 인식"),
    ("barbell",  "03", "바벨 추적"),
    ("align",    "04", "자세·바벨 정렬"),
    ("classify", "05", "동작 판정"),
    ("overlay",  "06", "분석 영상 생성"),
]


def _stage_row_html(state: str, stage_id: str, name: str) -> str:
    if state == "running":
        mark = '<span class="wl-spinner"></span>'
        status_html = ('<span class="stage-status running">'
                       '<span class="status-dot"></span>진행 중</span>')
    elif state == "done":
        mark = '<span class="stage-mark">✓</span>'
        status_html = '<span class="stage-status done">완료</span>'
    else:  # pending
        mark = '<span class="stage-mark">·</span>'
        status_html = ''
    return (f'<div class="stage-row stage-{state}">'
            f'{mark}'
            f'<span class="stage-id">{stage_id}</span>'
            f'<span class="stage-name">{name}</span>'
            f'{status_html}'
            f'</div>')


# ─── In-process analysis ─────────────────────────────────────
# 분석은 streamlit 프로세스 안에서 run_pipeline 을 직접(블로킹) 호출한다. NLF 는
# 부팅 시 _prewarm_nlf(@st.cache_resource)로 상주하므로 cold-start 가 없다.
# progress_cb(StageEvent)가 stage 별 start/done 을 콜백하면 그때그때 placeholder
# 에 rail 을 다시 그려 실시간 갱신한다. (예전 subprocess + Queue + @st.fragment
# 폴링 방식은 매 분석 cold-start 가 재발해 ~5배 느려 폐기.)

_STAGE_PROGRESS = {
    "decode": 0.05, "skeleton": 0.45, "barbell": 0.82,
    "align": 0.87, "classify": 0.94, "overlay": 1.00,
}


def _run_analysis(video_path, lift_type, metadata, job_id) -> None:
    """In-process 분석 — run_pipeline 을 직접 호출하고 StageEvent 콜백으로 진행
    rail 을 placeholder 에 실시간 렌더한다.

    NLF 는 부팅 시 _prewarm_nlf 로 이미 상주(autotune 완료)이므로 cold-start 없이
    바로 추론한다. run_pipeline 은 블로킹이지만, cb 안에서 placeholder.container()
    를 다시 그리면 streamlit 이 그때그때 프론트로 push 하므로 rail 이 실시간으로
    채워진다. 결과/에러는 session_state 에 담고 호출부에서 rerun.
    """
    panel = st.empty()
    stage_state = {k: ("pending", None) for k, _, _ in _STAGE_RAIL}

    def _paint(banner_label: str, banner_class: str, frac: float, sub=None) -> None:
        with panel.container():
            _render_progress_panel(banner_label, banner_class, stage_state, frac, sub=sub)

    def cb(ev: "StageEvent") -> None:
        if ev.stage in stage_state:
            if ev.status == "start":
                stage_state[ev.stage] = ("running", None)
            elif ev.status == "done":
                stage_state[ev.stage] = ("done", ev.elapsed)
        done = [k for k, (s, _) in stage_state.items() if s == "done"]
        base = max((_STAGE_PROGRESS[k] for k in done), default=0.02)
        # 진행 중 단계의 세부 진행률(ev.progress)을 진행바·라벨에 반영 (예: NLF 자세 추론 60%)
        frac = max(base, ev.progress) if (ev.status == "progress" and ev.progress) else base
        sub = ev.message if (ev.status == "progress" and ev.message) else None
        _paint("분석 중", "analyzing-banner", frac, sub=sub)

    _paint("분석 중", "analyzing-banner", 0.02)
    try:
        # 1단계 = 판정까지만(mesh 제외). mesh + AI 코멘트는 결과 화면의 '심화 분석'에서.
        result = run_pipeline(
            video_path=video_path, lift_type=lift_type,
            metadata=metadata, job_id=job_id,
            progress_cb=cb, device=DEVICE, with_mesh=False,
        )
        st.session_state.result = result
        st.session_state.pop("analysis_error", None)
    except Exception as e:
        import traceback
        traceback.print_exc()
        st.session_state.result = None
        st.session_state.analysis_error = f"{type(e).__name__}: {e}"


def _render_progress_panel(banner_label: str, banner_class: str,
                           stage_state: dict, progress_value: float,
                           show_cancel: bool = False, sub=None) -> None:
    st.markdown('<a class="sec-anchor" id="sec-analyze"></a>',
                unsafe_allow_html=True)
    if banner_class == "analyzing-banner":
        mark_html = '<span class="wl-spinner lg"></span>'
    elif "done" in banner_class:
        mark_html = '<span class="stage-mark done-mark">✓</span>'
    else:
        mark_html = '<span class="stage-mark err-mark">✕</span>'
    st.markdown(
        f'<div class="{banner_class}">'
        f'{mark_html}'
        f'<span class="analyzing-banner-text">{banner_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rail-label">진행 상황</div>',
                unsafe_allow_html=True)
    for stage_key, stage_id, name in _STAGE_RAIL:
        status, _ = stage_state.get(stage_key, ("pending", None))
        nm = f"{name} · {sub}" if (status == "running" and sub) else name
        st.markdown(
            _stage_row_html(status, stage_id, nm),
            unsafe_allow_html=True,
        )
    st.progress(min(max(progress_value, 0.0), 1.0))


if submitted:
    upload_path = st.session_state.uploaded_path
    if upload_path is None:
        st.error("먼저 영상을 업로드하세요.")
    else:
        clip_range = st.session_state.get("clip_range", None)
        duration = st.session_state.video_duration or 0.0

        # If the user trimmed the range, materialize the trim with ffmpeg
        # now (the live preview was just <video> start/end attrs).
        video_for_pipeline = upload_path
        if clip_range and duration > 0:
            start_s, end_s = float(clip_range[0]), float(clip_range[1])
            full = (start_s <= 0.05) and (end_s >= duration - 0.05)
            if not full and (end_s - start_s) >= 1.0:
                job_dir = os.path.dirname(upload_path)
                trimmed = os.path.join(job_dir, "input_trimmed.mp4")
                try:
                    with st.spinner("영상 클리핑 중…"):
                        _trim_video(upload_path, trimmed, start_s, end_s)
                    video_for_pipeline = trimmed
                except subprocess.CalledProcessError as e:
                    st.error(f"클리핑 실패 — 원본으로 진행. ({e})")

        metadata = {
            "attempt_weight_kg": float(attempt_weight),
            "gender": gender,
            "age_group": age_group,
            "weight_class": weight_class,
            "caption": caption,
            "clip_range_sec": list(clip_range) if clip_range else None,
        }
        # In-process 분석 (NLF 는 부팅 prewarm 으로 상주 → cold-start 없음).
        # run_pipeline 은 블로킹이지만 progress_cb 가 rail 을 실시간 갱신한다.
        st.session_state.result = None
        st.session_state.pop("analysis_error", None)
        _run_analysis(
            video_path=video_for_pipeline,
            lift_type=lift_type,
            metadata=metadata,
            job_id=st.session_state.job_id,
        )
        st.rerun()

# Surface any error left over from the last completed analysis.
if st.session_state.get("analysis_error"):
    st.error(f"분석 실패 — {st.session_state.pop('analysis_error')}")


# ============================================================
# 03 — Result
# ============================================================
result = st.session_state.result
if result is not None:
    verdict = result["verdict"]
    is_success = verdict["verdict_idx"] == 1
    prob_pct = (verdict["prob_success"] if is_success
                else verdict["prob_fail"]) * 100
    meta = result["metadata"]

    st.markdown('<a class="sec-anchor" id="sec-result"></a>', unsafe_allow_html=True)
    eyebrow("04", "판정 결과")

    mark = "✓" if is_success else "✕"
    label = "성공" if is_success else "실패"

    vcol, mcol = st.columns([1.1, 1], gap="medium")
    with vcol:
        st.markdown(
            f"""
<div class="verdict">
  <div class="verdict-mark">{mark}</div>
  <div class="verdict-label">{label}</div>
  <div class="verdict-pct">모델 확신도 · {prob_pct:.1f}%</div>
</div>
            """,
            unsafe_allow_html=True,
        )
    with mcol:
        cells = [
            ("종목",       result["lift_label"]),
            ("시도 무게", f"{meta['attempt_weight_kg']:.1f} kg"
                          if meta.get("attempt_weight_kg") is not None else "—"),
            ("체급",       f"{meta['weight_class']} kg"),
            ("성별",       meta["gender"]),
            ("연령대",     meta["age_group"]),
            ("캡션",       meta.get("caption") or "—"),
        ]
        cell_html = "".join(
            f'<div class="meta-cell">'
            f'<span class="meta-k">{k}</span>'
            f'<span class="meta-v">{v}</span></div>'
            for k, v in cells
        )
        st.markdown(
            f'<div class="meta-grid">{cell_html}</div>',
            unsafe_allow_html=True,
        )

    # ---- Visualization row 1 — overlay video + barbell trajectory ----
    eyebrow("05", "시각화")
    vc1, vc2 = st.columns([1.2, 1], gap="medium")

    with vc1:
        overlay_path = result["paths"]["overlay_video"]
        if os.path.exists(overlay_path) and os.path.getsize(overlay_path) > 0:
            st.video(overlay_path)
            with open(overlay_path, "rb") as f:
                st.download_button(
                    "오버레이 영상 다운로드", f.read(),
                    file_name=f"overlay_{result['job_id']}.mp4",
                    mime="video/mp4",
                )
        else:
            st.markdown(
                '<div class="mesh-card">'
                '<div class="mesh-title">오버레이 영상</div>'
                '<div class="mesh-note">생성 실패</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with vc2:
        st.markdown(
            '<div class="viz-cap">바벨 궤적 (시간축)</div>',
            unsafe_allow_html=True,
        )
        barbell_csv_path = result["paths"].get("barbell_csv")
        if barbell_csv_path and os.path.exists(barbell_csv_path):
            _render_barbell_trajectory(
                barbell_csv_path,
                duration_s=st.session_state.get("video_duration") or None,
            )
        else:
            st.markdown(
                '<div class="mesh-card">'
                '<div class="mesh-title">바벨 궤적</div>'
                '<div class="mesh-note">CSV 없음</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    # ---- 이상적 동작 단계 레퍼런스 (종목별) — 본인 동작과 비교용 ----
    st.markdown('<div class="viz-cap">이상적인 동작 단계 — 표준 레퍼런스</div>',
                unsafe_allow_html=True)
    _ref_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "assets", "reference")
    _ref_imgs = (["snatch.png"] if result["lift_type"] == "snatch"
                 else ["clean.png", "jerk.png"])
    _shown = False
    for _ri in _ref_imgs:
        _rp = os.path.join(_ref_dir, _ri)
        if os.path.exists(_rp):
            st.image(_rp, use_container_width=True)
            _shown = True
    if _shown:
        st.caption("종목별 표준 동작 단계 — 위 오버레이·바벨 궤적과 비교해 보세요. "
                   "(포스터: FuBarbell — Diane Fu, powered by PushPress · "
                   "무료 다운로드 [pushpress.com/fubarbell](https://pushpress.com/fubarbell))")

    # ═══ 심화 분석 (2단계) — AI 코칭/실패 분석 + 3D 자세 홀로그램 ═══
    # 무거운 mesh(~4-5분)와 외부 LLM 호출을 판정과 분리해, 원할 때만 추가 실행한다.
    st.markdown('<a class="sec-anchor" id="sec-briefing"></a>', unsafe_allow_html=True)
    eyebrow("06", "심화 분석")
    _deep_key = f"deep_done::{result['job_id']}"

    if not st.session_state.get(_deep_key):
        st.markdown(
            '<div style="background:var(--surface); border:1px solid var(--line); '
            'border-left:3px solid var(--fg); padding:1.1rem 1.4rem; border-radius:2px; '
            'margin:0.4rem 0 1rem 0; font-size:13.5px; color:var(--fg-muted); line-height:1.7;">'
            '판정은 완료됐습니다. <b style="color:var(--fg);">AI 코칭·실패 원인 분석</b>과 '
            '<b style="color:var(--fg);">3D 자세 홀로그램</b>은 따로 실행합니다. '
            '아래 버튼을 누르면 추가 분석이 시작됩니다.</div>',
            unsafe_allow_html=True,
        )
        if st.button("심화 분석 실행 — AI 코칭 + 3D 자세 홀로그램",
                     type="primary", use_container_width=True):
            _mpanel = st.empty()

            def _mcb(ev: "StageEvent") -> None:
                with _mpanel.container():
                    st.markdown('<div class="rail-label">3D 자세 홀로그램 생성 중…</div>',
                                unsafe_allow_html=True)
                    if getattr(ev, "message", ""):
                        st.caption(ev.message)
                    st.progress(min(max(getattr(ev, "progress", 0.02) or 0.02, 0.02), 1.0))

            with st.spinner("심화 분석 — 3D 자세 홀로그램 생성 중"):
                try:
                    generate_mesh_for_result(result, device=DEVICE, progress_cb=_mcb)
                except Exception as _e:
                    st.warning(f"3D mesh 생성 실패(스킵): {_e}")
            st.session_state[_deep_key] = True
            st.session_state.result = result
            st.rerun()
    else:
        # AI 브리핑 (성공=코칭 / 실패=원인·교정·다음시도)
        _render_llm_comment(result, is_success)

        # 결과 공유 카드 (AI 분석 전체 반영)
        try:
            _comment = None
            _ss_key = f"llm_comment::{result.get('job_id')}::{LLM_MODEL}"
            _cached = st.session_state.get(_ss_key)
            if _cached and _cached[0] == "ok":
                _comment = _cached[1]
            _png = _build_share_card(result, comment=_comment)
            st.download_button(
                "결과 카드 이미지 다운로드 (공유용)", _png,
                file_name=f"jerk5_result_{result['job_id']}.png",
                mime="image/png",
                use_container_width=True,
            )
        except Exception as _e:
            st.caption(f"공유 카드 생성 실패: {_e}")

        # 3D mesh 홀로그램 — 가운데 좁은 칼럼(가로 dual-view 라 full-width 면 너무 큼)
        st.markdown('<div class="viz-cap">3D mesh 홀로그램 — 정면 · 측면</div>',
                    unsafe_allow_html=True)
        _mesh_video = (result.get("paths") or {}).get("mesh_video")
        if _mesh_video and os.path.exists(_mesh_video) and os.path.getsize(_mesh_video) > 0:
            _mc1, _mc2, _mc3 = st.columns([1, 6, 1])
            with _mc2:
                st.video(_mesh_video)
                with open(_mesh_video, "rb") as _hf:
                    st.download_button(
                        "홀로그램 영상 다운로드", _hf.read(),
                        file_name=f"hologram_{result['job_id']}.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )
        else:
            st.markdown(
                '<div class="mesh-card">'
                '<div class="mesh-title">3D mesh 홀로그램</div>'
                '<div class="mesh-note">생성 실패 또는 산출물 없음</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        # 심화 분석 마무리 — 구분선 + 완료 안내 + 하단 여백 (mesh 밑 허전함 해소)
        st.markdown(
            '<div style="margin-top:2.4rem; padding-top:1.4rem; '
            'border-top:1px solid var(--line); text-align:center; '
            'font-size:13px; color:var(--fg-muted); line-height:1.8;">'
            '심화 분석까지 완료되었습니다. '
            '<span style="color:var(--fg-faint);">다른 영상은 아래 '
            '<b>세션 초기화</b> 후 올려주세요.</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div style="height:2.2rem;"></div>', unsafe_allow_html=True)


# ============================================================
# Session reset (system-info section removed)
# ============================================================
if st.button("세션 초기화 (업로드 / 결과 지우기)", use_container_width=True):
    # in-process 분석은 블로킹이라 in-flight 상태가 없다 — 세션 키만 정리.
    st.session_state.result = None
    st.session_state.uploaded_path = None
    st.session_state.job_id = None
    st.session_state.video_duration = None
    st.session_state.pop("analysis_error", None)
    st.rerun()


# ============================================================
# Footer
# ============================================================
st.markdown(
    """
<div class="site-footer">
  <div>
    <div class="footer-credits">
      <b>Jerk5 Referee</b> <span class="dot">·</span>
      Self-hosted on local GPU
    </div>
    <div class="footer-stack">
      NLF (single-forward 2D+3D)  &nbsp;·&nbsp;
      YOLO + CoTracker3  &nbsp;·&nbsp;
      STGCN++ 19node C=5 · 5-fold  &nbsp;·&nbsp;
      SMPL-X gsplat hologram  &nbsp;·&nbsp;
      Gemini 3.5 Flash 브리핑
    </div>
  </div>
  <div class="footer-credits">© 2026</div>
</div>
    """,
    unsafe_allow_html=True,
)
