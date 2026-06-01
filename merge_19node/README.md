# Merge 19-node — skeleton 17 + barbell 2 → 19-node

NLF로 추출한 17-joint 3D skeleton과 바벨 2점(`barbell/`의 CoTracker3 추적 결과)을 하나의 **19-node 그래프**로 병합해, STGCN++ 입력 텐서 `(1, 3, T, 19, 1)`를 만드는 데이터 생성 단계입니다.

데이터 파이프라인상 위치:

```
skeleton/  (영상 → NLF 17-node 3D) ┐
                                    ├─→  merge_19node/  →  (1,3,T,19,1)  →  action_recognition/
barbell/   (영상 → 바벨 2-node)     ┘
```

## 구성

```
merge_19node/
├── merge_19node.py        17-node skeleton + barbell → 19-node npy 배치 생성 (entry)
└── barbell_alignment.py   바벨 2D 픽셀 → root-relative meter 정합 (merge_19node.py가 import)
```

## 입력 / 출력

| 종류 | 인자 | 형식 |
|---|---|---|
| skeleton 17 | `--skel-dir` | `skeleton_stgcn_*.npy` `(1,3,T,17,1)` root-relative m, H36M 17-joint |
| barbell | `--barbell-dir` | `cotracker_*.csv` (`frame_idx, side, x, y, visible`) — `barbell/` 산출물 |
| 2D pose | `--pose-dir` | `keypoints_2d_*.npy` `(T,17,3)` — 바벨 정합 anchor용 |
| 출력 | `--out-dir` | `skeleton_stgcn_*.npy` `(1,3,T,19,1)` — node 17 = barbell_L, 18 = barbell_R |

세 디렉토리에 **공통 clip key**(`KNSF_dayN_NNN`)가 모두 있는 클립만 병합하며, 누락분은 로그로 보고합니다. 출력이 이미 있으면 skip(resumable).

## 정합 방식 (`barbell_alignment.py`)

바벨 픽셀 좌표를 skeleton과 같은 root-relative meter 좌표계로 옮기는 핵심 로직:

- **scale (px→m)**: 양 어깨 사이 거리를 anchor로 환산. **per-clip median scale**(2026-05-26) — per-frame scale은 선수가 측면으로 회전할 때 어깨 px 거리가 급감해 scale이 폭주(바벨 좌표 ±5m)하므로, 클립 전체 median으로 고정(1,844 clip median CV 6%로 안정).
- **위치**: `barbell_m = wrist_m + (barbell_px − wrist_px) × scale`, 깊이는 `barbell.z = wrist.z`(그립 가정).
- **Y_FLIP = False**: v7·NLF skeleton 모두 image와 같은 y-down임을 검증(2026-05-28)해 부호 반전이 불필요.
- **L/R swap**: CSV의 side는 카메라 POV, skeleton joint는 선수 POV라 서로 거울상 → 병합 시 swap.
- **`--pose-format`**: `h36m`(NLF, wrist 13/16·shoulder 11/14) / `coco`(v7 레거시, wrist 9/10·shoulder 5/6) 분기. **NLF 데이터셋은 `h36m`**.

노드 순서는 `[skeleton 0–16, barbell_L=17, barbell_R=18]`로 고정입니다(STGCN++ 그래프 레이아웃과 일치, 변경 금지).

## 환경

루트 `environment-jerk5.yml`(`jerk5`)로 생성합니다. 이 단계는 numpy·pandas 만 있으면 동작합니다.

## 사용법

```bash
python merge_19node.py \
    --skel-dir    <skeleton_stgcn 디렉토리> \
    --barbell-dir <cotracker csv 디렉토리> \
    --pose-dir    <keypoints_2d 디렉토리> \
    --out-dir     <19-node 출력 디렉토리> \
    --pose-format h36m
```

옵션: `--limit N`(첫 N개·디버그), `--keys KNSF_day1_001,...`(특정 clip만), `--overwrite`.

추출된 19-node 데이터셋은 루트 README의 Google Drive 링크로 배포합니다(영상 미포함, `docs/DATA_CARD.md`).
