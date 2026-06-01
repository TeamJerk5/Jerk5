"""
config.py — 경로 / 상수 / 그래프 레이아웃.

env var fallback:
  JERK5_DATA_ROOT  data 디렉토리 (default: 19노드 dataset)
  JERK5_RUNS_DIR   학습 결과 저장 (default: ./runs)

19노드 branch:
  - DATA_ROOT default = data_v8_day5_v5_19node (19노드 splits)
  - H36M_GRAPH_LAYOUT = H36M_19NODE_GRAPH_LAYOUT (alias, 모든 코드가 자동 19노드 사용)
  - 17노드 layout은 H36M_17NODE_GRAPH_LAYOUT으로 별도 유지 (필요 시 reference)
"""
import os

# Paths (env var fallback)
DATA_ROOT = os.environ.get("JERK5_DATA_ROOT",
                            r"C:\Users\<user>\HSB\Jerk5\data_v8_day5_v5_19node")
RUNS_DIR  = os.environ.get("JERK5_RUNS_DIR",  os.path.abspath("./runs"))
SPLITS_DIR  = os.path.join(DATA_ROOT, "splits")
BY_LIFT_DIR = os.path.join(DATA_ROOT, "by_lift")

# Domain constants
LIFT_TYPES = ("snatch", "clean_jerk")
SPLIT_NAMES = ("train", "valid", "test")
LABEL_NAMES = ("fail", "success")            # index 0=fail, 1=success
LENGTH_POLICIES = ("stretch", "edge_pad", "front_pad")

# H36M 17-joint graph layout (mmaction STGCN 입력). reference용 유지.
H36M_17NODE_GRAPH_LAYOUT = {
    "num_node": 17,
    "inward": [
        (1, 0), (2, 1), (3, 2),               # right leg
        (4, 0), (5, 4), (6, 5),               # left leg
        (7, 0), (8, 7), (9, 8), (10, 9),      # spine + neck + head
        (11, 8), (12, 11), (13, 12),          # left arm
        (14, 8), (15, 14), (16, 15),          # right arm
    ],
    "center": 0,
}

# H36M 17 + barbell 2 (19-joint) layout. 추가 노드: 17=barbell_L, 18=barbell_R.
# 새 edge: (17,13)=barbell_L↔L_wrist, (18,16)=barbell_R↔R_wrist.
# barbell↔barbell edge는 생략 — wrist→thorax→wrist 경로(6 hop)로 message pass 충분.
H36M_19NODE_GRAPH_LAYOUT = {
    "num_node": 19,
    "inward": [
        (1, 0), (2, 1), (3, 2),               # right leg
        (4, 0), (5, 4), (6, 5),               # left leg
        (7, 0), (8, 7), (9, 8), (10, 9),      # spine + neck + head
        (11, 8), (12, 11), (13, 12),          # left arm
        (14, 8), (15, 14), (16, 15),          # right arm
        (17, 13),                              # barbell_L ↔ L_wrist
        (18, 16),                              # barbell_R ↔ R_wrist
    ],
    "center": 0,
}

# 19노드 branch default: 모든 코드(model.py, SSL launcher)가 H36M_GRAPH_LAYOUT을 import.
# 이 alias 한 줄로 자동 19노드 적용.
H36M_GRAPH_LAYOUT = H36M_19NODE_GRAPH_LAYOUT
