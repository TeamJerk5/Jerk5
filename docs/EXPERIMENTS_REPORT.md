# Jerk5 AI Referee — 실험 결과 요약

> **목표**: 역도 인상(snatch) / 용상(clean & jerk) 영상에서 성공/실패 자동 판정
> **데이터**: 1,843 clip (19-node 학습 기준; 좌표 데이터셋 전체는 1,844 → `DATA_CARD.md`) · 5-fold stratified CV (fold당 test ~180–190)
> **백본 패밀리**: GCN (skeleton-based action recognition)

이 문서는 최종 모델에 도달하기까지의 실험 흐름과 의사결정 근거를 정리한 요약입니다. 최종 판정 backbone은 `STGCN++ SSL FT + 19-node + elbow_amplify_ramp (C=5)`이며, 성능 수치는 모두 NLF 스켈레톤·5-fold stratified CV·test set 기준입니다.

---

## 실험 흐름

```
Step 1.  Hyperparameter 탐색  →  Best config 확정
Step 2.  Backbone 비교 (5종)  →  STGCN++ 채택
  2-c. SSL pretrain (전 backbone)  →  데이터 부족 보완 · 천장 확인
Step 3.  성능 고도화 (STGCN++ + SSL 위에)
  3a. Barbell 노드 추가 (17→19, C=3)     →  lockout/press-out cue 직접 입력
  3b. Angle feature (elbow_amplify → ramp, C=5) →  hard case (팔꿈치 락아웃) 해결
```

---

## Step 1. Hyperparameter 탐색 → Best config

5/7–5/8, **139 runs** (target_T × length_policy × batch_size × class_weight × LR/WD).

| 변수 | 탐색 범위 | 채택 |
|---|---|---|
| `length_policy` | stretch / edge_pad / front_pad | **stretch** |
| `target_T` | snatch {333, 419, 492} · cj {666, 815, 927} | **snatch 333 / cj 666** |
| `batch_size` | 16, 32, 64 | **16** |
| `lr` × `wd` | 1e-2/1e-3/1e-4/1e-5 grid | **1e-3 / 1e-4** |
| `class_weight` | none / balanced / inverse | **none** |

> 이후 모든 비교 실험은 이 config 고정.

---

## Step 2. Backbone 비교 — "작은 데이터엔 단순한 backbone, 그중 STGCN++"

5/17 동일 sweep · 17 H36M joint · scratch (no pretrain) · stretch · bs16 · lr 1e-3 · wd 1e-4.
**우선지표 = recall_fail (rF)**: 실패 동작(press-out·lockout 미달)을 놓치지 않는 것이 판정의 본질이므로, acc/F1이 fold variance 내에서 갈릴 때는 rF로 우선순위를 정한다.

### 2-a. test 성능 (5-fold mean, rF 기준 정렬)

**clean_jerk — 동일조건 sweep (T=333, stretch, bs16)** · 어려운 종목이라 backbone 변별력이 가장 큼

| Backbone | acc | F1 | **recall_fail** |
|---|---|---|---|
| **STGCN++** | **0.926** | **0.918** | **0.842** |
| ProtoGCN | 0.916 | 0.907 | 0.816 |
| CTR-GCN + FR-Head | 0.907 | 0.898 | 0.804 |
| BlockGCN | 0.895 | 0.885 | 0.790 |

> 동일조건 cj sweep에서 **STGCN++가 acc · F1 · rF 전 지표 1위**. 2위 ProtoGCN 대비 F1 **+1.1pt** / rF **+2.6pt**, BlockGCN 대비 F1 **+3.3pt** 로 격차가 극명.
> *ST-GCN은 cj를 동일조건(T=333)으로 돌린 5-fold run이 없어 직접 비교에서 제외.* best-config(T=666·edge_pad) 기준 F1 0.923 / rF 0.831 참고값이며, **우선지표 rF가 STGCN++(0.842)에 못 미친다**.

**snatch (T=333)** · 쉬운 종목이라 천장(F1≈0.96)에 근접해 backbone 간 차이가 소멸

| Backbone | acc | F1 | **recall_fail** |
|---|---|---|---|
| **STGCN++** | 0.959 | 0.956 | **0.917** |
| ST-GCN | 0.962 | 0.959 | 0.911 |
| BlockGCN | 0.946 | 0.943 | 0.909 |
| CTR-GCN | 0.954 | 0.951 | 0.903 |
| ProtoGCN | 0.945 | 0.941 | 0.903 |
| CTR-GCN + FR-Head | 0.939 | 0.935 | 0.885 |

> snatch는 전 backbone이 fold std(±0.02~0.05) 안에 몰려 **통계적 동률**. ST-GCN이 acc/F1에서 +0.003 높지만 이는 std의 약 1/7로 무의미하며, **우선지표 rF는 STGCN++가 0.917로 최상위**. (params: ST-GCN 2.7M · STGCN++ 3.1M · ProtoGCN 8M+)

> **종합**: 변별력이 큰 cj에서 STGCN++가 전 지표 1위, snatch에서는 전원 동률이되 rF 최상위. 두 종목 모두 **우선지표 rF에서 STGCN++가 우위** — 단순 backbone 군(ST-GCN·STGCN++)이 BlockGCN/ProtoGCN을 누르고, 그 안에서 STGCN++가 best.

### 2-b. Train vs Valid loss — overfitting 근거 (fold0, clean_jerk)

| Backbone | train_loss (min) | valid_loss (min) | **gap** |
|---|---|---|---|
| ST-GCN | 0.135 | 0.310 | +0.18 |
| STGCN++ | 0.076 | 0.339 | +0.26 |
| CTR-GCN + FR-Head | 0.112 | 0.382 | +0.27 |
| ProtoGCN | 0.089 | 0.401 | +0.31 |
| **BlockGCN** | **0.013** | **0.432** | **+0.42** ← 심한 overfit |

**핵심 관찰**: 모델이 복잡할수록 train loss는 0.01 수준까지 떨어지지만 valid loss는 오히려 ↑.
1,843 clip 규모에서는 **표현력 큰 최신 backbone이 noise까지 외워버리는 over-parameterization** 현상이 명확.

### 2-c. SSL pretrain으로 데이터 부족을 보완해볼 수 있을까? (5/18~, HiCLR in-domain)

복잡한 backbone의 overfit 문제를 self-supervised pretrain으로 해결할 수 있을지 검증.
HiCLR (contrastive) in-domain pretrain (1,844 clip) → backbone 초기화 → 동일 5-fold FT.
**전 backbone에 모두 SSL pretrain 제작 후 비교** (총 50 runs = 5 backbone × 2 lift × 5 fold).

**snatch (T=333) — 5-fold mean**

| Backbone | scratch acc / F1 / rF | **+SSL acc / F1 / rF** | F1 Δ | rF Δ |
|---|---|---|---|---|
| ST-GCN | 0.962 / 0.959 / 0.911 | 0.958 / 0.956 / **0.928** | -0.003 | **+0.017** |
| **STGCN++** | 0.959 / 0.956 / 0.917 | **0.958 / 0.956 / 0.914** | 0 | -0.003 |
| CTR-GCN | 0.954 / 0.951 / 0.903 | 0.960 / 0.957 / 0.909 | +0.006 | +0.006 |
| BlockGCN | 0.946 / 0.943 / 0.909 | 0.958 / 0.956 / 0.914 | **+0.013** | +0.005 |
| ProtoGCN | 0.945 / 0.941 / 0.903 | 0.961 / **0.958** / 0.920 | **+0.017** | +0.017 |

**clean_jerk (T=333) — 5-fold mean**

| Backbone | scratch acc / F1 / rF | **+SSL acc / F1 / rF** | F1 Δ | rF Δ |
|---|---|---|---|---|
| ST-GCN | 0.930 / 0.923 / 0.831 | 0.930 / 0.923 / 0.842 | 0 | +0.011 |
| **STGCN++** | 0.926 / 0.918 / 0.842 | 0.931 / 0.924 / 0.828 | +0.006 | -0.014 |
| CTR-GCN+FRHead | 0.907 / 0.898 / 0.804 | 0.913 / 0.904 / 0.813 | +0.006 | +0.009 |
| BlockGCN | 0.895 / 0.885 / 0.790 | 0.924 / 0.917 / 0.842 | **+0.032** | **+0.052** |
| ProtoGCN | 0.916 / 0.907 / 0.816 | **0.937 / 0.931 / 0.854** | **+0.024** | **+0.038** |

*scratch cj의 ST-GCN은 동일조건(T=333) run이 없어 best-config(T=666) 값 — Δ는 참고치. 나머지 backbone과 +SSL 컬럼은 모두 T=333.*

**관찰** — STGCN++ 채택의 정량 근거:

1. **SSL 효과는 복잡 backbone일수록 큼** (BlockGCN cj F1 +0.032, ProtoGCN cj F1 +0.024 vs STGCN++ +0.006). 의도대로 "데이터 부족 → SSL이 일부 회복".

2. **SSL 후 snatch는 acc / F1 / rF 모두 좁은 plateau에 수렴**:
   - acc: 0.958 ~ 0.961 (스프레드 **0.003**, fold std ~0.018 이내)
   - F1: 0.956 ~ 0.958 (스프레드 **0.002**)
   - rF: 0.909 ~ 0.928 (스프레드 0.019, fold std ~0.045 이내)
   → snatch에선 backbone 복잡도의 이점이 **fold variance 이내로 완전히 무력화**.

3. **cj는 ProtoGCN_SSL이 acc / F1 / rF 단일 backbone best** (0.937 / 0.931 / 0.854). STGCN++ 단독 SSL은 cj rF가 0.828로 오히려 약간 ↓.
   → 그러나 STGCN++ + angle features 조합 (다음 단계) 에서 cj rF가 angle_B 변형 시 **0.860**까지 회복, **ProtoGCN_SSL (0.854) 능가** (recall_fail 우선 정책 기준 우세).

4. **선택 근거**:
   - snatch: STGCN++_SSL acc/F1/rF 모두 plateau 최상위권 (0.958/0.956/0.914)
   - 1,843 clip 규모의 ceiling이 SSL contrastive 자체에도 작용 → 더 큰 모델로의 확장 의미 ↓
   - STGCN++ (3.1M params) 는 ProtoGCN (8M+) 대비 **약 2.6배 경량** (속도·메모리 이점, params 기준 추정) + MMAction2 호환. 최종 모델 서비스 배포 시 GCN 판정 단계는 **warm 추론 1.1s** (서비스 end-to-end 실측) 로 skeleton·mesh 단계 대비 병목이 아님 → 정확도 동급이면 경량 backbone이 운영상 유리
   - 다음 axis (barbell 19 node, angle features) 와 결합 시 STGCN++ 가 **둘 다 단순한 채널 확장으로 흡수 가능** (ProtoGCN의 PRN 모듈은 추가 변경 필요)

→ **"SSL이 데이터 부족을 plateau 수준까지 회복시켰고, 그 천장에선 모든 backbone이 동급. 그렇다면 단순함 · 확장성 · 추론 효율(warm 1.1s)로 갈린다 → STGCN++ 채택"**.

---

## Step 3. 성능 고도화 (STGCN++ + SSL 베이스라인 위에)

> Step 2에서 확정한 **STGCN++ + SSL FT**를 베이스로, 추가 신호를 두 축으로 주입.

### 3a. Barbell 노드 추가 — 17 → 19 node

H36M 17 joint + **YOLO 바벨 keypoint 2** = 19 node. STGCN++ SSL FT 동일 setting.
*C = 입력 채널 수. 이 단계는 **C=3 (xyz 좌표) 고정**, node만 17→19로 늘려 barbell 효과만 격리한다 (elbow angle을 더한 C=5는 3b에서).*

**5-fold mean 비교** (barbell axis의 평균적 효과, C=3 고정)

| Lift | 모델 | acc | F1 | **recall_fail** |
|---|---|---|---|---|
| **snatch** | 17 STGCN++ SSL (no barbell) | 0.958 | 0.956 | 0.914 |
|  | **19 STGCN++ SSL (+barbell, C=3)** | **0.962** | **0.959** | **0.917** |
| **clean_jerk** | 17 STGCN++ SSL (no barbell) | 0.931 | 0.924 | 0.828 |
|  | **19 STGCN++ SSL (+barbell, C=3)** | **0.936** | **0.928** | **0.838** |

> 17 node → 19 node 전환만으로 snatch acc +0.004 / cj acc +0.005, cj recall_fail **+0.010** (barbell 좌표만 추가).
> 같은 axis (19 node) 를 ProtoGCN 에 적용하면 오히려 cj acc -0.006 으로 떨어짐 — **barbell axis가 STGCN++에 특히 잘 맞음**.

**Best fold 비교** (5-fold 중 best fold)

| Lift | 모델 | best fold | acc | F1 | **recall_fail** |
|---|---|---|---|---|---|
| **snatch** | 17 STGCN++ SSL | fold2 | 0.984 | 0.983 | 0.960 |
|  | **19 STGCN++ SSL (+barbell, C=3)** | fold2 | **0.989** | **0.989** | **0.987** |
| **clean_jerk** | 17 STGCN++ SSL | fold3 | 0.956 | 0.952 | 0.884 |
|  | **19 STGCN++ SSL (+barbell, C=3)** | fold3 | **0.961** | **0.958** | **0.913** |

> Snatch best fold 기준 **acc 0.984 → 0.989** (+0.5pt), **F1 0.983 → 0.989** (+0.6pt), **recall_fail 0.960 → 0.987** (+2.7pt).
> Clean & jerk best fold 기준 **acc 0.956 → 0.961** (+0.5pt), **F1 0.952 → 0.958** (+0.6pt), **recall_fail 0.884 → 0.913** (+2.9pt).

**해석**: 바벨은 lockout / press-out 판정의 가장 직접적인 visual cue.
H36M 17 joint만으로는 손목 끝까지 본 정도였지만, 바벨 keypoint를 그래프에 명시적으로 넣으면 GCN의 메시지 패싱이 "손목 ↔ 바벨" 엣지를 학습. 단순 STGCN++ 가 barbell 채널을 가장 잘 흡수.

---

### 3b. Angle feature 추가 — hard case 해결

**Hard case**: 팔꿈치가 완전히 펴졌는지(lockout) / 굽혔는지를 backbone이 안정적으로 잡지 못함.
→ elbow angle을 명시 채널로 입력 + amplify 변환.

5/19, STGCN++ SSL FT, 17 node — **5-fold mean acc / F1 / rF**.

**snatch (T=333)**

| `angle_mode` | acc | F1 | recall_fail | AUC |
|---|---|---|---|---|
| (no angle, baseline) | 0.958 | 0.956 | 0.914 | 0.974 |
| `angle` (raw) | 0.964 | 0.961 | 0.917 | 0.973 |
| `angle_A` (elbow_only) | 0.964 | 0.961 | 0.917 | 0.973 |
| **`angle_Aprime` (elbow_amplify)** | **0.967** | **0.965** | 0.917 | 0.975 |
| `angle_B` (elbow_rich) | 0.965 | 0.963 | 0.911 | **0.978** |

**clean_jerk (T=333)**

| `angle_mode` | acc | F1 | recall_fail | AUC |
|---|---|---|---|---|
| (no angle, baseline) | 0.931 | 0.924 | 0.828 | 0.944 |
| `angle` (raw) | 0.931 | 0.924 | 0.834 | 0.949 |
| `angle_A` (elbow_only) | **0.935** | **0.928** | 0.842 | 0.956 |
| **`angle_Aprime` (elbow_amplify)** | 0.934 | 0.927 | 0.839 | **0.958** |
| `angle_B` (elbow_rich) | 0.928 | 0.921 | **0.860** | 0.949 |

> **snatch**: `angle_Aprime` 이 acc / F1 모두 best (acc 0.958→0.967 **+0.9pt**, F1 0.956→0.965 **+0.9pt**, rF 보합).
> **clean_jerk**: `angle_A` 가 acc / F1 best, `angle_Aprime` 은 angle_A와 거의 동률 (acc 0.001 차이, F1 0.001 차이 — fold variance 이내). cj **recall_fail은 `angle_B` (elbow_rich) 가 0.860으로 가장 높음** (baseline 0.828 대비 **+3.2pt**).

> **선택 — `elbow_amplify` 계열 → 최종 `elbow_amplify_ramp`**: 17-node ablation에서 `angle_Aprime`(elbow_amplify)가 snatch acc/F1 명확한 우위 + cj에서 angle_A와 사실상 동률 + AUC 가장 안정. 이를 19-node·NLF 최종 파이프라인에서 **clamp-linear ramp(140–170°)** 변형으로 정련해 최종 채택했다. ramp는 amplify와 hard-case 판정이 동급이되 **AUC·recall_fail에서 일관된 미세 우위**(AUC 약 +0.004).
> raw angle은 0–π 전 구간을 균등 표현하지만, `elbow_amplify_ramp`는 **lockout 판정 구간(140–170°)에서 clamp 후 선형 증폭**해 hard case 결정 경계를 명시적으로 강조한다.

---

## 최종 모델

**`STGCN++ SSL FT + 19 node + elbow_amplify_ramp (C=5)`** — 모든 고도화 기법 통합.

```
Input:  (N, C=5, T, V=19, M=1)
        ├ C=3: xyz 좌표 (H36M 17 joint + barbell 2)
        └ C=2: elbow angle feature + ramp 증폭 (clamp-linear 140–170°)

Backbone: STGCN++ (mmaction2)
Pretrain: HiCLR in-domain contrastive (1,844 clip, 19 node, C=3 base)
FT:       backbone-lr-ratio 0.1, head Linear (2-way)
```

> **왜 snatch도 C=5인가**: snatch 단독으로는 19node **C=3** (0.962/0.959/0.917) 가 C=5 (0.959/0.956/0.909) 보다 5-fold mean이 근소하게 높다 (fold variance 이내). 그럼에도 ① **snatch·cj가 동일 입력 규격(C=5) 공유 → 서비스 파이프라인 단일화**, ② cj에서 angle이 주는 rF 이득(3b), ③ 17node ablation에서 `elbow_amplify` 계열이 snatch acc/F1 best(3b)였던 점을 종합해 **C=5로 통일**.

### 성능 (`elbow_amplify_ramp`, clamp-linear 140–170°)

| | snatch (T=333) | clean_jerk (T=666) |
|---|---|---|
| **5-fold mean** | acc 0.964 / F1 0.961 / rF 0.914 / AUC 0.971 | acc 0.925 / F1 0.918 / rF 0.853 / AUC 0.949 |
| **Best fold (test)** | fold2: **acc 0.984 / F1 0.983 / rF 0.973 / AUC 0.988** | fold3: **acc 0.956 / F1 0.952 / rF 0.899 / AUC 0.971** |

### 체크포인트

5-fold 전체 체크포인트(SSL backbone + fold0–4 × 2 lift)를 Google Drive로 배포하며(루트 README 링크 참조), 서비스는 fold 5개의 **soft-voting**으로 판정한다.

---

## 부록 — 실험 통계

- **총 실험 수**: **560 wandb runs** (entity `jerk5`, 12 projects · wandb 실측) — 로컬 `cv_summary` 집계 기준으로는 208 cv-run
- **wandb projects (12)**: *본문에서 다룬 6개* — `Jerk5_stage1_ablation` (hparam, 140) · `Jerk5_Backbones` (scratch, 60) · `Jerk5_SSL` (SSL FT, 90) · `Jerk5_STGCN` (barbell·angle, 93) · `Jerk5_STGCN_AdaptiveCW` (22) · `Jerk5_v5` (10). *그 외 6개* — `Jerk5_SSL_backbone` (7) · `Jerk5_STGCN_NLF` (17) · `jerk5-phase-completion` (21) · `Jerk5_STGCN_TEST_cmkkws` (43) · `Jerk5_STGCN_cmkkws` (37) · `Jerk5_STGCN_v7v8` (20)
- **기간**: 2026-05-07 ~ 2026-05-29
- **워크트리**: 4개 (main `code` + `code-stgcnpp-ssl-wt` + `code-stgcnpp-19node-wt` + `code-protogcn-19node-wt`)
- **GPU 시간**: wandb 전 run runtime 합산 **누적 약 89 hours** (560 runs / 12 projects · 단일 RTX 4000 Ada Generation 20GB 기준). 팀원 backbone 비교 `Jerk5_SSL_backbone`(18h) 포함
- **추론 시간 (실측)**: 최종 STGCN++ 서비스에서 GCN 판정 단계 **warm 1.1s** (첫 호출 9.8s, JIT warmup 포함; 서비스 end-to-end 측정). backbone별 분리 inference 벤치마크는 미측정 → backbone 간 속도 비교는 params 기준 추정
- **상세 raw 결과**: 총 208 cv-run · 39 카테고리 (전체 run 표는 본 요약에서 생략; 실험 추적은 wandb entity `jerk5`)
