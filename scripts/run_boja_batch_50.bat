@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "PYTHON=%ROOT%.venv-boja\Scripts\python.exe"
set "INPUT_DIR=%ROOT%output\boja_batch_50_input"
set "OUTPUT_DIR=%ROOT%output\boja_batch_50_output"
set "WORK_DIR=%ROOT%output\boja_batch_50_work"
set "BOJA_REPO=%ROOT%third_party\SMPL-Fitting"
set "LOCAL_TMP=%ROOT%.tmp"

if not exist "%LOCAL_TMP%" mkdir "%LOCAL_TMP%"
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

set "TEMP=%LOCAL_TMP%"
set "TMP=%LOCAL_TMP%"
set "TORCH_EXTENSIONS_DIR=%LOCAL_TMP%\torch_extensions"

"%PYTHON%" "%ROOT%scripts\configure_boja_for_armature.py" --boja-repo "%BOJA_REPO%" --iterations 50
if errorlevel 1 exit /b %errorlevel%

"%PYTHON%" "%ROOT%smpl_repair.py" ^
  --input-dir "%INPUT_DIR%" ^
  --output-dir "%OUTPUT_DIR%" ^
  --report-path "%OUTPUT_DIR%\smpl_repair_report.csv" ^
  --work-dir "%WORK_DIR%" ^
  --backend boja ^
  --transfer-topcodes ^
  --boja-repo "%BOJA_REPO%"

endlocal
