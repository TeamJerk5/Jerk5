# Jerk5 — Streamlit 데모 앱 (`app/`)

영상 업로드 → 3D 자세·바벨 궤적 복원 → 성공/실패 판정 → **(성공=코칭 / 실패=원인) AI 브리핑**까지를 한 화면에서 보여주는 Streamlit 통합 데모입니다.

> 프로젝트 전체 개요·파이프라인·결과·모델/데이터 배포는 루트 [`README.md`](../README.md)와 `docs/`를 참고하세요. 이 문서는 **app 실행·구조·운영**에 집중합니다.

## 실행 (Getting Started)

```powershell
conda env create -f ../environment-jerk5-service.yml   # 최초 1회 (루트 README '환경' 절 참고)
conda activate jerk5-service
# Drive(루트 README '모델 · 데이터')에서 체크포인트를 받아 배치한 뒤
streamlit run app.py --server.port 8502             # http://localhost:8502
```

- Gemini 키는 `.env`의 `GEMINI_API_KEY`로 주입합니다(`.env.example` 복사 후 작성; 없으면 AI 브리핑만 생략).
- 첫 접속 시 NLF 워밍업에 1~3분이 걸리고, 이후 분석은 warm 상태로 빠릅니다.
- 외부 공유용 고정 URL은 `start-tunnel.ps1`(Cloudflare) 참고.

## 프로젝트 구조

```
app/
├── app.py                Streamlit UI (업로드·trim·판정·결과·AI 브리핑)
├── configs/paths.py      백엔드 경로 (NLF/GCN/YOLO ckpt·상위 모듈 위치, JERK5_* env)
└── pipeline/
    ├── pipeline.py          run_pipeline 진입점 (orchestrate re-export)
    ├── orchestrate.py       NLF 백엔드 오케스트레이션 → result 계약
    ├── config.py            런타임 상수 (LIFT_CONFIG·STORAGE_DIR 등)
    ├── skeleton.py          NLF single-forward 2D+3D
    ├── skeleton_overlay.py  원본 위 skeleton 오버레이 (cv2/numpy, self-contained)
    ├── barbell.py           YOLO + CoTracker3 (상위 barbell/ 서브프로세스 호출)
    ├── merge_19node.py      barbell alignment → 19-node merge
    ├── gcn_inference.py     STGCN++ 19-node 5-fold soft-voting 판정
    ├── llm_analysis.py      VLM(Gemini) 성공 코칭 / 실패 원인 브리핑
    └── mesh_viewer.py       NLF SMPL-X → gsplat 홀로그램 (env.bat subprocess)
```

판정 backend와 상위 모듈(`action_recognition/`·`barbell/`·`merge_19node/`·`service/mesh_gs_poc/`)의 위치는 `configs/paths.py`가 환경변수(`JERK5_*`)와 릴리스 구조로 해석합니다.

## 개발·운영 노트 (Ops Notes)

- 분석은 streamlit 프로세스 내부(in-process)에서 실행되고, NLF 모델은 부팅 시 prewarm으로 상주합니다. subprocess-per-분석 대비 cold-start를 피해 약 5배 빠릅니다.
- GPU 공유 환경에서는 streamlit이 NLF(~3GB)를 점유하므로 사용 후 종료해 회수합니다. NLF 추출은 동시에 1개 프로세스만 실행합니다(동시 실행 시 GPU deadlock).
- 무거운 자산(gsplat 빌드 환경 + SMPL-X, YOLO weight)은 복사하지 않고 상위 `service/`·`barbell/`를 참조합니다.
- 업로드 영상은 `storage/<job_id>/`에 저장되며, VLM은 원본 영상을 그대로 native video input으로 사용합니다.

## 라이선스

코드 **MIT** (루트 [`LICENSE`](../LICENSE)). NLF·SMPL-X·YOLO 등 의존 모델과 데이터는 각 원 라이선스를 따릅니다(루트 README · `docs/DATA_CARD.md` 참고).
