@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "VENV=%ROOT%.venv-boja"

where uv >nul 2>nul
if errorlevel 1 (
  echo uv was not found on PATH.
  echo Install uv first, or install Miniconda and create a Boja environment manually.
  exit /b 1
)

echo Creating project-local Boja Python environment:
echo   "%VENV%"
uv venv "%VENV%" --python 3.10
if errorlevel 1 exit /b %errorlevel%

echo Installing Boja dependencies.
uv pip install --python "%VENV%\Scripts\python.exe" ^
  pip wheel setuptools numpy==1.23.5 pyyaml smplx termcolor tqdm plotly dash pyzmq flask flask-socketio ^
  trimesh==3.23.5 scipy pandas openpyxl ninja open3d torch torchvision
if errorlevel 1 exit /b %errorlevel%

echo Installing chumpy with legacy build isolation disabled.
"%VENV%\Scripts\python.exe" -m pip install chumpy --no-build-isolation --no-cache-dir
if errorlevel 1 exit /b %errorlevel%

echo.
echo Boja Python is ready:
echo   "%VENV%\Scripts\python.exe"
echo.
echo Run:
echo   set "BOJA_PYTHON=%VENV%\Scripts\python.exe"
echo   run_smpl_repair_boja.bat

endlocal
