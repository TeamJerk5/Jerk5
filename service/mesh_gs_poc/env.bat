@echo off
REM === jerk5-service + gsplat CUDA JIT build environment (CUDA 11.8 / MSVC 14.39) ===
REM Usage: env.bat <script.py> [args...]
REM Proven recipe — see memory project_jerk5_service_mesh_gs.md.
call "C:\Users\<user>\miniconda3\Scripts\activate.bat" jerk5-service
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.39 >nul
set "CUDA_HOME=C:\Users\<user>\miniconda3\envs\jerk5-service"
set "CUDA_PATH=%CUDA_HOME%"
set "NVCC_PREPEND_FLAGS=-DWIN32_LEAN_AND_MEAN -DNOMINMAX"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "TORCH_CUDA_ARCH_LIST=8.9"
set "TORCH_EXTENSIONS_DIR=%~dp0.torch_ext"
python %*
