@echo off
REM Standard 3DGS training (no encoder — verifies COLMAP + gsplat correctness)
REM Stack: Python 3.10.11, torch 2.4.1+cu124, gsplat 1.5.3+pt24cu124

call "%~dp0.venv\Scripts\activate.bat"

echo ============================
echo Standard 3DGS (COLMAP sparse points -> direct optimization)
python -c "import torch; print(f'torch={torch.__version__}, CUDA={torch.cuda.is_available()}'); from gsplat.cuda._backend import _C; print('gsplat CUDA backend: loaded')"
echo ============================

python train_standard_3dgs.py %*
