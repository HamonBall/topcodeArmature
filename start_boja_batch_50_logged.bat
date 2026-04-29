@echo off
setlocal

set "ROOT=%~dp0"
set "OUT=%ROOT%output\boja_batch_50_output"
if not exist "%OUT%" mkdir "%OUT%"

call "%ROOT%run_boja_batch_50.bat" > "%OUT%\boja_batch_50.log" 2> "%OUT%\boja_batch_50.err.log"

endlocal
