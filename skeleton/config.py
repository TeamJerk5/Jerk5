"""
config.py — NLF skeleton 추출 설정.

skeleton 추출은 NLF(Neural Localizer Fields) single-forward 만 사용한다.
구 v7 파이프라인(RTMDet + MotionAGFormer + SynSP)은 폐기됨 — 배경은 ../docs 참고.
"""
import os

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 체크포인트 디렉토리 (JERK5_CHECKPOINTS_DIR 환경변수로 override)
CHECKPOINTS_DIR = os.environ.get(
    "JERK5_CHECKPOINTS_DIR",
    os.path.join(PROJECT_ROOT, "checkpoints"),
)

# TF32 (Ada Lovelace) — matmul 가속, 정확도 손실은 무시 가능 수준.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ============================================================
# NLF (Neural Localizer Fields, NeurIPS 2024) — single-forward 2D+3D pose
#   H36M 17 native 출력(변환 0), detection 내장, per-joint uncertainty 동시 반환.
#   출처: https://github.com/isarandi/nlf  (코드 MIT, 가중치 non-commercial)
# ============================================================
NLF_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "nlf_l_multi_0.3.2.torchscript")
NLF_SKELETON = "h36m_17"
NLF_DEFAULT_FOV_DEGREES = 55.0    # 카메라 intrinsic 모를 때 가정 fov
NLF_NUM_AUG = 1                   # test-time augmentation 횟수 (1=fastest, 5=robust)
NLF_DETECTOR_THRESHOLD = 0.3
NLF_INTERNAL_BATCH_SIZE = 64
NLF_FRAME_BATCH = 8               # 동시 처리 frame 수 — sweet spot (2026-05-28)
