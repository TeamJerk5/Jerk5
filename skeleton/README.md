# Skeleton Extraction — NLF (final)

역도 영상에서 **NLF(Neural Localizer Fields) single-forward**로 17-joint 3D skeleton을 추출하는 단계입니다(단일 모델로 2D+3D 동시 출력). 바벨 2-node 추출은 `../barbell/`, 17+2 → 19-node 병합은 `../merge_19node/`가 담당합니다.

## NLF를 채택한 이유

초기 v7 파이프라인(RTMDet-nano + ViTPose-B → MotionAGFormer-S 3D lift)은 **3D lift-up 단계에서 depth(z) 압축**이 발생해, lockout/press-out 같은 antero-posterior 손목 모션 신호를 잃는 문제가 있었습니다. NLF는 lift-up이 모델 내부에 포함돼 별도 lifter 단계가 없고, fail 모션의 z-range를 훨씬 잘 보존합니다.

```
v7 (deprecated): mp4 → RTMDet + ViTPose → COCO-17 2D → coco_to_h36m → MotionAGFormer-S lift → H36M-17 3D
NLF (현재):       mp4 → NLF single forward → H36M-17 2D + H36M-17 3D (+uncertainty), root-relative meters
```

검증 근거 (day6_040 success vs day6_044 fail, 같은 선수):

| z range (m) | v7 | NLF | 비율 |
|---|---|---|---|
| L_wrist (success/fail) | 0.213 / 0.201 | 0.362 / 0.422 | NLF 약 2× |
| R_wrist (success/fail) | 0.239 / 0.261 | 0.578 / 0.786 | NLF 약 3× |

v7은 success/fail의 z-range가 거의 같지만(lifter가 fail 모션을 압축), NLF는 fail이 success보다 17–36% 큰 z-range를 보여 생체역학적으로 타당합니다.

## 구성

```
skeleton/
├── extract_full_nlf.py    NLF single-forward 추출 (resumable, JSON 로그)
└── config.py              NLF / checkpoint 설정 (JERK5_CHECKPOINTS_DIR env 지원)
```

## 사전 준비

- conda 환경: 루트 `environment-jerk5.yml` 로 생성 (`jerk5`; torch 2.x + CUDA)
- NLF torchscript 체크포인트 `nlf_l_multi_0.3.2.torchscript` — 외부 pretrained([github.com/isarandi/nlf](https://github.com/isarandi/nlf)에서 다운로드; 가중치 non-commercial). 위치는 `config.py`의 `CHECKPOINTS_DIR` 또는 환경변수 `JERK5_CHECKPOINTS_DIR`로 지정.

## 사용법

```bash
# NLF 추출 — clip 디렉토리 → skeleton/keypoints
export JERK5_CHECKPOINTS_DIR=<NLF torchscript 디렉토리>
python extract_full_nlf.py --out_dir <출력 디렉토리>
#   옵션: --limit N (처음 N개), --keys KNSF_day1_001,... (특정 클립), --overwrite
#   기본 동작: 출력이 이미 있으면 skip → resumable
#
# 이후 17 + barbell 2 → 19-node 병합은 ../merge_19node/ 참고
```

추출 출력:

```
<out>/
├── skeleton_stgcn/      (1, 3, T, 17, 1) root-relative meters  → STGCN 입력
├── keypoints_2d/        (T, 17, 3) H36M pixel + confidence      → 19-node 병합·overlay
├── keypoints_3d_raw/    (T, 17, 3) raw mm camera-space
└── extraction_log.json  per-clip {T, n_no_det, ms_per_frame}
```

참고: 원본 영상은 저작권상 비공개이며(`../docs/DATA_CARD.md`), 추출된 좌표 데이터셋은 루트 README의 Google Drive 링크로 배포합니다.

## NLF 특성 / 주의사항

1. **Per-frame inference** — single-image 모델이라 frame 간 jitter가 존재(temporal smoothing 없음). 단 jitter(~mm) ≪ motion(~수백 mm)이라 분류 영향은 미미.
2. **Largest-bbox 선택** — 한 프레임에 여러 사람이 잡히면 bbox 면적이 가장 큰 사람을 선수로 가정. 추출 후 `extraction_log.json`의 `n_no_det`로 누락 점검 권장.
3. **Camera FOV 가정** — `NLF_DEFAULT_FOV_DEGREES = 55.0`으로 absolute 3D를 추정. 모든 down-stream은 root-relative 기준이라 relative motion·각도 metric에는 영향 없음.
4. **SynSP 후처리 금지** — H3.6M daily-activity prior가 역도 overhead pose를 OOD로 보고 motion을 ~96% 압축시킴. raw NLF 출력을 그대로 사용.
5. **단위 변환** — NLF native 출력은 camera-space mm. `extract_full_nlf.py`의 `to_stgcn_format_meters()`가 `/1000` 후 root-relative 처리해 meters로 저장(~[-0.5, 0.5] m).
