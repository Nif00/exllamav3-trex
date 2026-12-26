@echo off
rem Build the exllamav3 extension in place (Windows, CUDA 12.9, MSVC 2022 build tools).
rem Usage:  build_trex.bat [path\to\python.exe]
rem Override CUDA_PATH / TORCH_CUDA_ARCH_LIST in the environment if your setup differs.
setlocal
set "PY=%~1"
if "%PY%"=="" set "PY=python"
if not defined VSCMD_VER call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "CUDA_HOME=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
if not defined TORCH_CUDA_ARCH_LIST set "TORCH_CUDA_ARCH_LIST=8.6"
set DISTUTILS_USE_SDK=1
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
"%PY%" setup.py build_ext --inplace
