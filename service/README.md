# Jerk5 Service — Mesh 렌더 코어 (`service/mesh_gs_poc`)

판정 결과를 **3D mesh 홀로그램**으로 시각화하는 렌더 코어입니다. NLF가 출력한 SMPL-X 정점을 gsplat(3D Gaussian Splatting)으로 정면·측면 dual-view 영상으로 렌더합니다. Streamlit 데모(`../app`)의 `pipeline/mesh_viewer.py`가 `env.bat` 서브프로세스로 호출합니다.

> gsplat은 CUDA 확장을 런타임 빌드하므로, 반드시 `env.bat`(jerk5-service 활성화 + MSVC + CUDA arch)을 통해 실행해야 합니다. 자체 실행 진입점은 없고 app이 호출하는 렌더 라이브러리입니다.

## 구성

```
service/mesh_gs_poc/
├── gs_dual.py        SMPL-X verts → 정면·측면 홀로그램 dual-view mp4 (메인 렌더)
├── extract_faces.py  SMPL-X 모델에서 face 인덱스 추출 → smplx_faces.npy (1회 준비)
└── env.bat           gsplat CUDA JIT 빌드 환경 (jerk5-service 활성화)
```

SMPL-X 정점(verts)은 app의 `pipeline/skeleton.py`(NLF in-process)가 생성하고, gs_dual.py가 이를 받아 렌더합니다.

## 사용

```powershell
# 최초 1회: SMPL-X faces 추출 (모델 zip 경로 지정)
env.bat extract_faces.py --zip <SMPL-X model zip> --out .

# 렌더 (app 이 내부적으로 호출; 수동 실행 예시)
env.bat gs_dual.py --in_dir <verts dir> --elev -15 --tan_scale 0.8 --thin 0.15
```

## 외부 의존

- **SMPL-X** 모델 — face 추출용 (원 배포처 라이선스 확인: `smpl-x.is.tue.mpg.de`)
- **gsplat**(CUDA 빌드) · **torch**(cu124) — `jerk5-service` 환경에 포함

대용량 자산(SMPL-X 모델 등)은 저장소에 포함하지 않습니다. 데모 실행은 루트 [`README.md`](../README.md) · `../app`을 참고하세요.
