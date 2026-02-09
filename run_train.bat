@echo off
REM Launch training with clean Python 3.10 venv + pre-compiled gsplat
REM Stack: Python 3.10.11, torch 2.4.1+cu124, gsplat 1.5.3+pt24cu124

call "%~dp0.venv\Scripts\activate.bat"

echo ============================
echo Python: %~dp0.venv\Scripts\python.exe
python -c "import torch; print(f'torch={torch.__version__}, CUDA={torch.cuda.is_available()}'); from gsplat.cuda._backend import _C; print('gsplat CUDA backend: loaded')"
echo ============================

python train_with_viz.py --epochs 100 --lr 1e-3 %*
