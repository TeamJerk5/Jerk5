"""Central path config for the Jerk5 app/service pipeline.

릴리스 레이아웃(jerk5-release/) 기준 경로. 무거운 체크포인트(NLF·GCN·YOLO)는
저장소에 미포함이라 환경변수로 지정한다(미설정 시 기본 상대경로 — ckpt 를 직접
배치할 때 쓰인다). 개별 pipeline step 은 여기 정의만 보고 on-disk 레이아웃을 모른다.
"""
from __future__ import annotations

import os
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent          # app/
JERK5_ROOT = SERVICE_DIR.parent                               # jerk5-release/

# mesh(gsplat) 코어 — service/mesh_gs_poc. env.bat 이 .torch_ext CUDA 빌드 캐시
# 경로를 하드코딩하므로 mesh 자산은 반드시 이 위치여야 한다.
LEGACY_SERVICE_DIR = JERK5_ROOT / "service"
MESH_GS_DIR = LEGACY_SERVICE_DIR / "mesh_gs_poc"

# barbell 추출 (YOLO + CoTracker3) — barbell/. weight(5data_best.pt)는 미포함(Drive).
BARBELL_REPO_DIR = JERK5_ROOT / "barbell"
BARBELL_MODEL_PATH = Path(os.environ.get(
    "JERK5_BARBELL_CKPT", str(BARBELL_REPO_DIR / "5data_best.pt")))

# NLF single-forward 2D+3D — torchscript ckpt 미포함(Drive). env var override.
NLF_CHECKPOINT = Path(os.environ.get(
    "JERK5_NLF_CKPT", str(JERK5_ROOT / "checkpoints" / "nlf_l_multi_0.3.2.torchscript")))

# STGCN++ 판정 코드(model/dataset 재사용) — action_recognition/.
GCN_CODE_DIR = JERK5_ROOT / "action_recognition"
# barbell_alignment (17+2 → 19-node merge) — merge_19node/.
MERGE_19NODE_DIR = JERK5_ROOT / "merge_19node"
# 5-fold soft-voting 체크포인트 디렉토리 — 미포함(Drive). env var override.
GCN_CKPT_SNATCH_DIR = Path(os.environ.get(
    "JERK5_GCN_CKPT_SNATCH", str(JERK5_ROOT / "checkpoints" / "gcn_snatch")))
GCN_CKPT_CJ_DIR = Path(os.environ.get(
    "JERK5_GCN_CKPT_CJ", str(JERK5_ROOT / "checkpoints" / "gcn_clean_jerk")))

# 판정 입력 규약 (학습과 일치해야 함)
GCN_TARGET_T = {"snatch": 333, "clean_jerk": 666}
GCN_NUM_FOLDS = 5
GCN_NUM_CHANNELS = 5
GCN_ANGLE_MODE = "elbow_amplify_ramp"
GCN_LENGTH_POLICY = "stretch"


def gcn_fold_ckpt(lift: str, fold: int) -> Path:
    base = GCN_CKPT_SNATCH_DIR if lift == "snatch" else GCN_CKPT_CJ_DIR
    return base / f"fold{fold}" / "best.pth"


# action_recognition 의 top-level 모듈(config/dataset/model)을 sys.path 로 노출.
# 다른 곳에서 같은 이름 모듈을 점유했을 수 있으니 stale cache 를 떨궈낸 뒤 추가한다.
_SHARED_MODULE_NAMES = ("config", "dataset", "model")


def _drop_shared_modules() -> None:
    import sys
    for name in list(sys.modules):
        if name in _SHARED_MODULE_NAMES or any(
            name.startswith(p + ".") for p in _SHARED_MODULE_NAMES
        ):
            del sys.modules[name]


def add_gcn_paths_to_sys() -> None:
    """action_recognition + merge_19node 를 sys.path 에 올린다.

    model/dataset(GCN 판정)과 barbell_alignment(19-node merge)을 import 가능하게.
    """
    import sys
    _drop_shared_modules()
    for _d in (GCN_CODE_DIR, MERGE_19NODE_DIR):
        sp = str(_d)
        if sp not in sys.path:
            sys.path.insert(0, sp)
