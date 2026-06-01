# Jerk5 Weightlifting Dataset (NLF skeleton)

올림픽 역도(인상/용상)의 **성공·실패 판정**을 위한 3D skeleton 시퀀스 데이터셋입니다.
대한역도연맹(KWF) 공개 경기 중계 영상에서 동작 구간을 클리핑하고, pretrained **NLF(Neural Localizer Fields)** single-forward로 추출한 skeleton·keypoint 파생 데이터입니다.

---

## 출처 · 라이선스 · 개인정보 (먼저 읽어주세요)

- **출처**: 대한역도연맹(KWF) 공개 유튜브 경기 영상 → 동작 구간 클리핑 → NLF로 좌표 추출.
- **목적**: 학술·연구·교육용(비영리). **무단 재배포 및 상업적 이용을 금지**합니다.
- **원본 영상 미포함**: 저작권·초상권 보호를 위해 mp4 등 영상은 **일절 포함하지 않으며**, 추출된 **좌표/수치 데이터만** 제공합니다(사실상 비식별화).
- **개인정보**: 클립은 `KNSF_dayX_YYY` 형식의 **익명 ID**이며, 선수 실명 등 직접 식별자는 없습니다. 다만 인구통계(성별·연령대·체급)가 포함되며 **U18(미성년) 구간이 포함**됩니다.
- 영상 원저작권은 대한역도연맹(KWF)/촬영 주체에 있습니다. 2차 이용 시 권리 확인을 권장합니다.
- 파일 prefix `KNSF_`는 데이터 내부 약어이며, 출처는 위 대한역도연맹(KWF)입니다.
- 참고: 루트 README 의 **데모 스크린샷**은 이 데이터셋(KWF)이 아니라 IWF 공식 방송 영상 프레임이며, 비영리 연구·교육 시연(공정이용)으로 사용했습니다.

---

## 데이터 구조

```
jerk5_nlf_data/
├── skeleton_stgcn/        NLF 17-node 3D skeleton (모델 입력 원본)      
├── skeleton_19node/       NLF 19-node (17 skeleton + barbell L/R 2)     
├── keypoints_2d/          NLF 2D keypoint (이미지 픽셀)                 
├── keypoints_3d_raw/      NLF 3D raw keypoint (카메라 좌표, mm)          
├── barbell/               바벨 트래킹 (CoTracker, 픽셀좌표)               
├── clip_metadata.csv      클립별 라벨·메타데이터 
└── DATA_CARD.md           (이 문서)
```

---

## 파일 포맷

| 파일 | shape / 컬럼 | 설명 |
|---|---|---|
| `skeleton_stgcn/*.npy` | `(1, 3, T, 17, 1)` float32 | Human3.6M 17-joint 3D, **root-relative meters** |
| `skeleton_19node/*.npy` | `(1, 3, T, 19, 1)` float32 | 위 17 + barbell L/R(index 17,18), root-relative meters |
| `keypoints_2d/*.npy` | `(T, 17, 3)` float32 | 2D keypoint, 이미지 픽셀 `(x, y, score)` |
| `keypoints_3d_raw/*.npy` | `(T, 17, 3)` float32 | NLF 원본 3D (카메라 좌표, mm 단위) |
| `barbell/cotracker_*.csv` | `frame_idx, side(L/R), x, y, visible` | 바벨 양끝 픽셀 궤적 |
| `clip_metadata.csv` | 아래 참조 | 클립 라벨·메타 |

- `T` = 클립별 프레임 수(가변). skeleton 축 의미: `(N=1, C=3[xyz], T, V[joints], M=1[person])`.
- **clip_metadata.csv 컬럼**: `clip_id, raw_id, clip_no, clip_name, created_at, lift_type, success_fail, gender, age_group, weight_class, judge_result, category_label, failure_subtype, include_for_training, training_exclude_reason`
  (내부 GCS 경로·객체목록 등은 공유본에서 제거됨)
- 라벨 매핑: `clip_name` ↔ `success_fail` (또는 `category_label`).

---

## 통계 (1,844 clips)

| 항목 | 분포 |
|---|---|
| 종목(lift_type) | snatch 940 / clean_jerk 904 |
| 판정(success_fail) | success 1127 / fail 717 |
| 성별(gender) | male 1036 / female 808 |
| 연령(age_group) | adult 926 / U18 918 |
| 체급(weight_class) | 15종 |

**라벨 기준**: `success_fail`은 심판 판정. `judge_result` = white-light 수(0–3)이며 **2–3 = success, 0–1 = fail**.

---

## 사용 예시

```python
import numpy as np, glob
f = glob.glob("skeleton_19node/*KNSF_day1_001.npy")[0]
x = np.load(f)          # (1, 3, T, 19, 1) float32, root-relative meters
# 모델 입력 형태 (N, M, T, V, C) 등으로 transpose 후 사용

import pandas as pd
meta = pd.read_csv("clip_metadata.csv")
label = meta.set_index("clip_name")["success_fail"]   # clip_name -> success/fail
```
