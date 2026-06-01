# Jerk5 AI Referee — 참고문헌 (References)

> 역도 인상/용상 영상 자동 판정 프로젝트가 참고·차용·실험·조사한 논문·코드·모델·데이터셋 목록입니다.
> 최종 채택 모델뿐 아니라 비교 실험한 백본, 문헌으로만 조사한 비교군, NLF로 대체된 v7 중간 모델까지 함께 적었습니다 — 방법을 어떻게 선정하고 발전시켰는지 드러내기 위해서입니다.
> 팀원이 담당한 서비스 영역(Gemini LLM 브리핑·Streamlit UI·Cloudflare 배포)과 범용 유틸리티 라이브러리는 제외했습니다. 논문 서지정보는 로컬 BibTeX/CITATION과 arXiv로 교차검증했습니다.

**굵은 항목**이 최종 파이프라인에 채택한 모델입니다. 나머지는 각 항목 끝에 비교 실험 / 문헌 조사 / 검토 후 미채택 중 무엇이었는지 밝혔습니다.

---

## A. 3D 자세 추정 (Pose / Skeleton Estimation)

스켈레톤 추출 파이프라인. v1~v7에서는 여러 모델을 조합하다가, 최종적으로 NLF 단일 forward로 통합했습니다.

- **NLF (Neural Localizer Fields)** — Sárándi & Pons-Moll. *"Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation."* NeurIPS 2024. arXiv:2407.07532 · `github.com/isarandi/nlf`
  단일 forward로 H36M-17 3D + COCO-17 2D + SMPL-X 정점을 동시에 출력한다. v7의 step 1~4를 전면 대체한 **최종 채택** 모델.

### v5~v7 파이프라인 — NLF로 대체된 중간 모델

이 단계의 모델들은 모두 실제로 학습·추론까지 돌려본 뒤 NLF로 통합되며 폐기됐다.

- **ViTPose (ViTPose-B)** — Xu, Zhang, Zhang, Tao. *"ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation."* NeurIPS 2022. arXiv:2204.12484 — v7의 2D keypoint 추정(86M).
- **RTMDet (RTMDet-nano)** — OpenMMLab. *"RTMDet: An Empirical Study of Designing Real-Time Object Detectors."* 2022. `github.com/open-mmlab/mmdetection` — v7의 사람 검출.
- **RTMPose** — Jiang et al. *"RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose."* 2023. arXiv:2303.07399 — mmpose 내 후보로 검토했으나 실제 추론은 ViTPose-B를 사용(미채택).
- **MotionAGFormer (MotionAGFormer-S)** — Mehraban, Adeli, Taati. *"MotionAGFormer: Enhancing 3D Human Pose Estimation with a Transformer-GCNFormer Network."* WACV 2024. arXiv:2310.16288 · `github.com/TaatiTeam/MotionAGFormer` — v5-1~v7의 2D→3D lifting(4.8M).
- **TCPFormer** — Liu, Liu, Liu, Li. *"TCPFormer: Learning Temporal Correlation with Implicit Pose Proxy for 3D Human Pose Estimation."* AAAI 2025. arXiv:2501.01770 — ~v5까지의 2D→3D lifting. 경량화를 위해 MotionAGFormer로 교체.
- **SynSP** — *"SynSP: Synergy of Smoothness and Precision in Pose Sequences Refinement."* CVPR 2024. `github.com/InvertedForest/SynSP` — v6~v7의 3D temporal refinement. NLF 전환 후 폐기.

### 문헌으로만 조사 (비교 검토)

- **SmoothNet** — *"SmoothNet: A Plug-and-Play Network for Refining Human Poses in Videos."* ECCV 2022 — SynSP와 비교 검토.
- **MHFormer** — *"MHFormer: Multi-Hypothesis Transformer for 3D Human Pose Estimation."* CVPR 2022 — COCO-17 → H36M-17 변환 휴리스틱의 원본 구현 출처.

### 검토 후 미채택 (3D pose 후보)

- **MeTRAbs** — Sárándi, Linder, Arras, Leibe. *"MeTRAbs: Metric-Scale Truncation-Robust Heatmaps for Absolute 3D Human Pose Estimation."* IEEE T-BIOM 2021 (확장: WACV 2023, arXiv:2212.14474). arXiv:2007.07227 · `github.com/isarandi/metrabs`
- **MogaNet** — Li et al. *"MogaNet: Multi-order Gated Aggregation Network."* ICLR 2024. arXiv:2211.03295 · `github.com/Westlake-AI/MogaNet`
- **PoseMamba** — Huang, Liu, Xian, Qiu. *"PoseMamba: Monocular 3D Human Pose Estimation with Bidirectional Global-Local Spatio-Temporal State Space Model."* AAAI 2025. arXiv:2408.03540

---

## B. 동작 분류 GCN (Skeleton-based Action Recognition)

성공/실패 판정 백본. 6종을 비교 실험한 뒤 ST-GCN++를 채택했다.

### 백본 (Backbones)

- **ST-GCN++** — Duan, Wang, Chen, Lin. *"PYSKL: Towards Good Practices for Skeleton Action Recognition."* ACM MM 2022. arXiv:2205.09443 · `github.com/kennymckormick/pyskl` — **최종 채택**(3.1M).
- **ST-GCN** — Yan, Xiong, Lin. *"Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition."* AAAI 2018. arXiv:1801.07455 · `github.com/yysijie/st-gcn` — 비교 실험.
- **CTR-GCN** — Chen, Zhang, Yuan, Li, Deng, Hu. *"Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition."* ICCV 2021. arXiv:2107.12213 · `github.com/Uason-Chen/CTR-GCN` — 비교 실험.
- **FR-Head** — Zhou, Liu, Wang. *"Learning Discriminative Representations for Skeleton Based Action Recognition."* CVPR 2023. arXiv:2303.03729 · `github.com/zhysora/FR-Head` — CTR-GCN 위에 얹는 auxiliary contrastive head. 비교 실험.
- **BlockGCN** — Zhou et al. *"Overcoming Topology Agnosticism: Enhancing Skeleton-Based Action Recognition through Redefined Skeletal Topology Awareness."* CVPR 2024. arXiv:2305.11468 · `github.com/ZhouYuxuanYX/BlockGCN` — 비교 실험.
- **ProtoGCN** — Liu, Liu, Ren, Wang, Wang, Sun. *"Revealing Key Details to See Differences: A Novel Prototypical Perspective for Skeleton-based Action Recognition."* CVPR 2025. arXiv:2411.18941 · `github.com/firework8/ProtoGCN` — 비교 실험.

### 문헌으로만 조사 (실험 미수행)

- **MS-G3D** — CVPR 2020. arXiv:2003.14111 · `github.com/kenziyuliu/MS-G3D`
- **InfoGCN** — CVPR 2022. arXiv:2204.14375 · `github.com/stnoah1/infogcn`
- **HD-GCN** — ICCV 2023. arXiv:2208.10741 · `github.com/Jho-Yonsei/HD-GCN`
- **DeGCN** — IEEE TIP 2024. `github.com/WoominM/DeGCN_pytorch`

### SSL Pretrain (self-supervised)

- **HiCLR** — Zhang, Lin, Liu. *"Hierarchical Consistent Contrastive Learning for Skeleton-Based Action Recognition with Growing Augmentations."* AAAI 2023. arXiv:2211.13466 · `github.com/JHang2020/HiCLR` — **채택**한 in-domain contrastive pretrain(H36M 17-joint에 적응).
- **AimCLR** (`github.com/Levigty/AimCLR`), **DSTA-Net** (`github.com/lshiwjx/DSTA-Net`), **MoCo** — 각각 HiCLR 프레임워크·인코더·momentum contrastive 구조의 기반. 조사.
- 조사만 수행: MAMP (ICCV 2023, arXiv:2308.07092), SkeletonMAE (arXiv:2307.08476), STARS (arXiv:2407.10935), USDRL (arXiv:2412.09220). NTU SSL→FT 경로는 사용하지 않음.

### 프레임워크

- **MMAction2** — OpenMMLab. STGCN/STGCN++의 실제 구현체. `github.com/open-mmlab/mmaction2`
- **PYSKL** — STGCN++·CTR-GCN 등 skeleton action recognition 툴킷. `github.com/kennymckormick/pyskl`

---

## C. 바벨 검출·추적 (Barbell Tracking)

lockout/press-out 판정의 직접적인 cue. 검출 → 추적의 다단계 파이프라인.

- **YOLO (Ultralytics)** — `github.com/ultralytics/ultralytics` — 바벨 plate L/R bbox를 프레임마다 검출(자체 학습 가중치)해 CoTracker3의 seed로 사용. **채택**.
- **CoTracker3** — Karaev et al. *"CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos."* 2024 (ICCV 2025). arXiv:2410.11831 · `github.com/facebookresearch/co-tracker` — 바벨 plate 포인트를 클립 전체에서 추적(occlusion 관통)해 19-node 그래프의 barbell keypoint 2점을 만든다. **채택**.
- **Grounding DINO** — `IDEA-Research/grounding-dino-tiny`. "barbell." 텍스트 프롬프트로 zero-shot bbox를 얻는 POC seed로 검토. 최종 미채택.
- **SAM / SAM2** — Meta (SAM2 arXiv:2408.00714). seed point 정밀화 POC로 검토. 최종 미채택.

---

## D. 메시 & 렌더링 (Mesh & Visualization)

판정 결과를 3D mesh 홀로그램으로 시각화한다.

- **SMPL-X** — Pavlakos, Choutas, Ghorbani, Bolkart, Osman, Tzionas, Black. *"Expressive Body Capture: 3D Hands, Face, and Body from a Single Image."* CVPR 2019. arXiv:1904.05866 · `smpl-x.is.tue.mpg.de` · 라이브러리 `github.com/vchoutas/smplx` — body mesh(정점 10,475). NLF가 SMPL-X 정점을 직접 출력한다. **채택**.
- **3D Gaussian Splatting** — Kerbl, Kopanas, Leimkühler, Drettakis. *"3D Gaussian Splatting for Real-Time Radiance Field Rendering."* SIGGRAPH / ACM TOG 2023. arXiv:2308.04079 — mesh 정점을 surfel gaussian으로 렌더(학습 없는 forward-only). **채택**.
- **gsplat** — nerfstudio. Gaussian splatting CUDA 래스터라이저. `github.com/nerfstudio-project/gsplat` — 렌더 백엔드.

---

## E. 데이터셋 (Datasets)

- **대한역도연맹(KWF) 역도 경기 영상** (in-house) — 인상 940 + 용상 904 = 1,844 클립. success/fail·종목·메타 라벨. 공개 데이터셋이 아니다. **채택**. (데이터 파일 prefix 는 `KNSF_dayN_NNN` 내부 약어.)
- **Human3.6M (H36M)** — 17-joint 표준. 3D skeleton 입출력과 GCN 그래프 레이아웃의 기준. **채택**.
- **NTU RGB+D (60/120)** — skeleton action recognition 표준 벤치마크. SSL cross-domain 후보였으나 in-domain(H36M)만 사용. 조사.
- **AthletePose3D** — CVPR 2025 CVSports Workshop. 스포츠 동작 특화 3D pose. MotionAGFormer/TCPFormer fine-tuned 체크포인트의 출처. 조사.
- **COCO (17 keypoints)** — 2D keypoint 포맷(ViTPose·NLF의 2D 출력). H36M 변환 전 중간 포맷.
- **바벨 검출 학습 데이터 (Roboflow Universe)** — YOLO 바벨/plate 검출기 fine-tuning 에 사용한 공개 데이터셋 5종. **채택**.
  - Personal. *plate-detection* v6 (2025). Roboflow Universe. https://universe.roboflow.com/personal-4yjis/plate-detection-xvycd/dataset/6
  - Personal. *barbell-detector* v12 (2022). Roboflow Universe. https://universe.roboflow.com/personal-yvwij/barbell-detector-svmfh/dataset/12
  - Barak Bn. *Weightlifting* v2 (2024). Roboflow Universe. https://universe.roboflow.com/barak-bn-ogl1n/weightlifting-54wkm/dataset/2
  - Francisco Workspace. *Weightlifting Judge 2.0* v5 (2024). Roboflow Universe. https://universe.roboflow.com/francisco-workspace/weightlifting-judge-2.0/dataset/5
  - ProjektCiezary. *Weightlifting Plates* v11 (2025). Roboflow Universe. https://universe.roboflow.com/projektciezary/weightlifting-plates/dataset/11

---

## F. 핵심 라이브러리 / 프레임워크 (연구 파이프라인)

| 라이브러리 | 버전 | 용도 |
|---|---|---|
| `mmaction2` | 1.2.0 | GCN(STGCN++) 구현 |
| `mmpose` / `mmdet` | 1.3.2 / 3.3.0 | ViTPose-B 2D pose · RTMDet 검출 (v7) |
| `mmcv` / `mmengine` | 2.1.0 / 0.10.7 | OpenMMLab 공통 |
| `ultralytics` | 8.4.33 | YOLO 바벨 검출 |
| `gsplat` | 1.5.3 | Gaussian splatting 렌더 |
| `smplx` | 0.1.28 | SMPL-X body model |
| `wandb` | 0.26.1 | 실험 추적 |
| `timm` | 1.0.x | ViTPose backbone 가중치 |
| `torch-dct` | 0.1.6 | SynSP DCT |
| `trimesh` / `open3d` | 4.4.1 / 0.18.0 | mesh/point cloud (SynSP 환경) |

---

> 취합 근거: 외부 repo의 README/CITATION, 바벨·메시 코드의 import 및 requirements, GCN 모델 조사 노트에서 모았고, 논문 제목·저자·venue는 arXiv로 교차검증했다(GCN 백본 6종 + 3DGS + SMPL-X). GitHub URL이 로컬에 남아 있지 않던 항목(PoseMamba·TCPFormer)은 repo 링크를 생략했다. 팀원 서비스 영역(Gemini·Streamlit·Cloudflare)은 목록에서 제외했다.
