# Jerk5 — STGCN++ Training & Evaluation

3D skeleton 시퀀스로부터 역도 **인상/용상의 성공·실패를 분류**하는 STGCN++ 학습·평가 코드입니다. HiCLR in-domain SSL로 사전학습한 STGCN++를 19-node·C=5 입력으로 fine-tune하고, 5-fold stratified CV로 평가합니다.

## 개요

- **모델**: STGCN++ — mmaction2 STGCN backbone에 PYSKL(*Duan et al., 2022, arXiv:2205.09443*) 구성을 적용. `gcn_adaptive='init'`(학습형 그래프 잔차), `gcn_with_res=True`, `tcn_type='mstcn'`(multi-scale dilated TCN). 약 1.38M params. 진입점 `model.STGCNPlusPlusClassifier`.
- **입력**: 19-node(H36M 17-joint + barbell L/R 2) · C=5 — `(1, 5, T, 19, 1)`. 채널 = `[x, y, z, amplified_elbow_angle, elbow_angle_velocity]`.
- **best config**: `length-policy stretch`, `target-T` 인상 333 / 용상 666, `batch-size 16`, `angle-mode elbow_amplify_ramp`(clamp-linear 140–170°), SSL pretrain → differential-LR fine-tune(head 1e-3 / backbone 1e-4, `--backbone-lr-ratio 0.1`).
- **결정성**: `cudnn.deterministic=True` + worker-safe seeding으로 `--num-workers`와 무관하게 비트단위 재현.

## 결과 (best config, 5-fold CV · test mean ± std)

| 종목 | accuracy | macro-F1 | AUC | recall (fail) |
|---|---|---|---|---|
| 인상 (snatch, T=333) | 0.964 ± 0.017 | 0.961 ± 0.019 | 0.971 ± 0.024 | 0.914 ± 0.048 |
| 용상 (clean & jerk, T=666) | 0.925 ± 0.036 | 0.918 ± 0.039 | 0.949 ± 0.021 | 0.853 ± 0.048 |

실험 과정·결과 요약(backbone·SSL·barbell·angle 의사결정 흐름)은 `../docs/EXPERIMENTS_REPORT.md` 참고.

## 코드 구조

```
action_recognition/
├── main.py                  진입점 + argparse + seed_everything
├── config.py                paths, GRAPH_LAYOUT(19-node), LIFT_TYPES 등 상수
├── dataset.py               WeightliftingDataset + length policy(stretch/edge_pad/front_pad) + angle feature
├── model.py                 STGCNPlusPlusClassifier (STGCN backbone + STGCN++ kwargs + linear head)
├── trainer.py               run_epoch + train_one_fold + summarize_folds + worker-safe seeding
├── metrics.py               compute_metrics + build_criterion (class-weight 옵션)
├── wandb_logger.py          wandb 로깅 helper (선택)
├── make_19node_splits.py    17-node splits → 19-node path 매핑
├── window_extract_19node.py SSL corpus (N, 100, 19, 3) 생성
├── ssl/                     HiCLR in-domain SSL pretrain (scripts/)
└── auto_nlf_ssl_ft.sh / auto_nlf_ft_ramp.sh   재현 레시피
```

## 데이터

NLF 좌표 데이터셋은 루트 README의 Google Drive 링크로 배포합니다(영상 미포함, `../docs/DATA_CARD.md`). 레이아웃:

```
$JERK5_DATA_ROOT/
├── splits/cv5/
│   ├── snatch_fold{0..4}_{train,valid,test}.csv
│   └── clean_jerk_fold{0..4}_{train,valid,test}.csv
└── (각 CSV의 npy_path 컬럼이 가리키는 .npy 파일들; shape (1, 3, T, 19, 1))
```

CSV 필수 컬럼: `clip_name, npy_path, label, success_fail` (+ 메타: `lift_type, judge_result, gender, age_group, weight_class`).

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `JERK5_DATA_ROOT` | (config.py) | 데이터 디렉토리. 로컬 환경에 맞게 override 권장 |
| `JERK5_RUNS_DIR` | `./runs` | 학습 결과 저장 |
| `WANDB_API_KEY` | (없음) | 있으면 wandb 활성, 없으면 비활성 |

## 학습

### best config 재현 (권장)

```bash
# 1) SSL in-domain pretrain → fine-tune (snatch + clean_jerk)
bash auto_nlf_ssl_ft.sh

# 2) best-config fine-tune (angle-mode = elbow_amplify_ramp)
bash auto_nlf_ft_ramp.sh
```

데이터 전처리부터 직접 하려면: `../merge_19node/`(19-node npy 생성) → `make_19node_splits.py` → `window_extract_19node.py` → `ssl/scripts/hiclr_pretrain_stgcnpp.py` → fine-tune.

### 단일 실행

```bash
python main.py \
  --lift snatch --target-T 333 \
  --length-policy stretch --batch-size 16 \
  --angle-mode elbow_amplify_ramp \
  --lr 1e-3 --weight-decay 1e-4 \
  --cv 5 --tag stgcnpp_19node_ramp
```

SSL backbone에서 fine-tune하려면 `--pretrained-backbone <ckpt> --backbone-lr-ratio 0.1`. `--cv-fold` 생략 시 5-fold 전체를 순차 학습하고 `cv_summary.json`에 mean/std를 집계합니다.

주요 인자: `--lift`(snatch|clean_jerk), `--target-T`, `--length-policy`(stretch|edge_pad|front_pad), `--batch-size`, `--angle-mode`, `--class-weight`(none|balanced|inverse), `--patience`(default 10), `--seed`(default 42), `--num-workers`(default auto).

## 설계 노트

- **19-node 그래프** (`config.py`의 `H36M_19NODE_GRAPH_LAYOUT`): 노드 0–16 = H36M 17-joint, 노드 17 = barbell_L, 18 = barbell_R. edge `(17,13)`·`(18,16)`으로 양 손목과 연결해 wrist↔barbell 관계를 명시적으로 message-pass. 좌표 정합은 `../merge_19node/barbell_alignment.py`(per-clip median 어깨 너비 scale anchor, `Y_FLIP=False`, grip 가정 `barbell.z = wrist.z`).
- **angle 채널**: elbow 각도를 lockout 판정 구간(140–170°)에서 clamp-linear ramp로 증폭(`elbow_amplify_ramp`)하고, 각속도를 추가해 C=5 구성. lockout/press-out 같은 미세 신호를 강조하는 것이 목적.
- **SSL pretrain**: HiCLR(MoCo 2-branch contrastive)를 raw xyz corpus로 in-domain 사전학습한 뒤, 첫 conv/`data_bn`만 채널 수 차이로 재초기화하고 나머지 backbone weight를 그대로 fine-tune.

## 한계

인상 940 / 용상 904 클립을 5등분하면 fold당 test ~180개로, fold별 난이도 편차가 큽니다(용상 recall_fail std ≈ 0.09). 따라서 단일 fold 결과는 신뢰하기 어렵고 **5-fold mean ± std**로 비교해야 합니다.
