@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "PYTHON=python"

if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
  set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
)

"%PYTHON%" "%ROOT%smpl_repair.py" ^
  --input-dir "%ROOT%input" ^
  --output-dir "%ROOT%output\smpl_repaired" ^
  --report-path "%ROOT%output\smpl_repaired\smpl_repair_report.csv" ^
  --backend passthrough

endlocal
