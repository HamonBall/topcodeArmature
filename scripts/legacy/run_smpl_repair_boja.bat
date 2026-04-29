@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "BOJA_REPO=%ROOT%third_party\SMPL-Fitting"
set "LOCAL_TMP=%ROOT%.tmp"

if not exist "%LOCAL_TMP%" mkdir "%LOCAL_TMP%"
set "TEMP=%LOCAL_TMP%"
set "TMP=%LOCAL_TMP%"
set "TORCH_EXTENSIONS_DIR=%LOCAL_TMP%\torch_extensions"

if not defined BOJA_PYTHON (
  echo BOJA_PYTHON is not set.
  echo.
  echo This wrapper needs a real Python environment with Boja dependencies:
  echo   pyyaml smplx torch open3d trimesh termcolor tqdm plotly dash zmq
  echo.
  echo To create a local environment, run:
  echo   setup_boja_python_uv.bat
  echo.
  echo Example:
  echo   set "BOJA_PYTHON=%ROOT%.venv-boja\Scripts\python.exe"
  echo   run_smpl_repair_boja.bat
  exit /b 1
)

set "PYTHON=%BOJA_PYTHON:"=%"

if not defined BOJA_ITERATIONS (
  set "BOJA_ITERATIONS=500"
)

if not exist "%PYTHON%" (
  echo BOJA_PYTHON does not point to an existing python.exe:
  echo   "%PYTHON%"
  exit /b 1
)

rem This wrapper expects a local DavidBoja/SMPL-Fitting checkout at:
rem   third_party\SMPL-Fitting

"%PYTHON%" "%ROOT%scripts\configure_boja_for_armature.py" --boja-repo "%BOJA_REPO%" --iterations %BOJA_ITERATIONS%
if errorlevel 1 exit /b %errorlevel%

"%PYTHON%" "%ROOT%smpl_repair.py" ^
  --input-dir "%ROOT%input" ^
  --output-dir "%ROOT%output\smpl_repaired" ^
  --report-path "%ROOT%output\smpl_repaired\smpl_repair_report.csv" ^
  --work-dir "%ROOT%output\smpl_work" ^
  --backend boja ^
  --transfer-topcodes ^
  --boja-repo "%BOJA_REPO%"

endlocal
