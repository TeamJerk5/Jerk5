"""
pipeline/config.py — 런타임이 실제로 import 하는 상수만 둔다.

판정 백엔드 경로(NLF/GCN ckpt)·채널·각도 설정의 단일 출처는 configs/paths.py
(GCN_*) 다. 과거 팀 C=3 classifier 의 ckpt_pattern / CHECKPOINTS_DIR /
LABEL_NAMES / 19-node graph 상수는 NLF C=5 a' 백엔드로 교체되며 모두 제거했다
(19-node graph 정본은 code-stgcnpp-19node-wt). 여기 남은 건 app.py /
orchestrate.py / llm_analysis.py 가 실제로 쓰는 것뿐이다.
"""
import os

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 업로드 영상 + job 산출물 저장 루트 (storage/<job_id>/...).
STORAGE_DIR = os.environ.get(
    "REFEREE_STORAGE_DIR",
    os.path.join(APP_ROOT, "storage"),
)

# ============================================================
# Lift-specific config
# 표시명(label)만 둔다. target_T(길이 정규화)·채널(C=5)·각도 설정의
# 단일 출처는 configs/paths.py (GCN_TARGET_T 등) 다.
# ============================================================
LIFT_CONFIG = {
    "snatch": {"label": "인상 (Snatch)"},
    "clean_jerk": {"label": "용상 (Clean & Jerk)"},
}

# 5-fold soft-voting ensemble: 각 영상이 5개 fold ckpt 를 통과하고 softmax 평균.
N_FOLDS = 5

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
