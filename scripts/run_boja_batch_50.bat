@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "PYTHON=%ROOT%.venv-boja\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Boja Python environment was not found:
  echo   "%PYTHON%"
  echo Run setup_boja_python_uv.bat first.
  exit /b 1
)

"%PYTHON%" "%ROOT%scripts\run_boja_batch_50.py"

endlocal
