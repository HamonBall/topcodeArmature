@echo off
setlocal

for %%I in ("%~dp0.") do set "ROOT=%%~fI\"
set "BLENDER="
set "REFERENCE=%~1"
set "REFERENCE_FILE="
set "INPUT_DIR=%ROOT%input"
set "REDUCED_DIR=%ROOT%output\reduced_20k_smooth"
set "REDUCTION_REPORT=%ROOT%output\reduced_20k_smooth\reduction_report.csv"

if not defined REFERENCE set "REFERENCE=1039A.obj"

echo ============================================================
echo Avatar processing pipeline
echo ============================================================
echo.
echo Input folder:
echo   %INPUT_DIR%
echo.
echo Reduced mesh folder:
echo   %REDUCED_DIR%
echo.

for %%B in (
  "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
  "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe"
  "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
  "C:\Program Files\Blender Foundation\Blender 4.1\blender.exe"
  "C:\Program Files\Blender Foundation\Blender 4.0\blender.exe"
) do (
  if exist %%~B set "BLENDER=%%~B"
)

if not defined BLENDER (
  echo ERROR: Blender executable was not found in the common install paths.
  echo Edit this batch file and set BLENDER to your blender.exe path.
  echo.
  pause
  exit /b 1
)

if not exist "%INPUT_DIR%\*.obj" (
  echo ERROR: No OBJ files were found in:
  echo   %INPUT_DIR%
  echo.
  echo Put source avatar OBJ files in the input folder, then run this batch again.
  echo.
  pause
  exit /b 1
)

if exist "%INPUT_DIR%\%REFERENCE%" (
  set "REFERENCE_FILE=%REFERENCE%"
) else (
  if exist "%INPUT_DIR%\%REFERENCE%.obj" (
    set "REFERENCE_FILE=%REFERENCE%.obj"
  )
)

if not defined REFERENCE_FILE (
  echo ERROR: Reference OBJ was not found:
  echo   %INPUT_DIR%\%REFERENCE%
  echo.
  echo Run this batch as:
  echo   process_all_avatars.bat YourReference.obj
  echo.
  pause
  exit /b 1
)

echo Reference pose:
echo   %REFERENCE_FILE%
echo.

echo [1/3] Reducing input meshes...
"%BLENDER%" --background --python "%ROOT%scripts\reduce_obj_faces.py" -- ^
  --input-dir "%INPUT_DIR%" ^
  --output-dir "%REDUCED_DIR%" ^
  --report-path "%REDUCTION_REPORT%" ^
  --target-faces 20000

if errorlevel 1 (
  echo.
  echo ERROR: Mesh reduction stage failed.
  echo Check:
  echo   %REDUCTION_REPORT%
  echo.
  pause
  exit /b 1
)

echo.
echo [2/3] Creating skeletons and weights...
"%BLENDER%" --background --python "%ROOT%scripts\skeleton.py" -- ^
  --input-dir "%REDUCED_DIR%" ^
  --output-dir "%ROOT%output\armature_weights" ^
  --report-path "%ROOT%output\armature_weights\skeleton_report.csv" ^
  --weight-method deterministic

if errorlevel 1 (
  echo.
  echo ERROR: Skeleton and weighting stage failed.
  echo Check:
  echo   %ROOT%output\armature_weights\skeleton_report.csv
  echo.
  pause
  exit /b 1
)

echo.
echo [3/3] Matching poses to the reference...
"%BLENDER%" --background --python "%ROOT%scripts\pose_match_topcodes.py" -- ^
  --input-dir "%REDUCED_DIR%" ^
  --blend-dir "%ROOT%output\armature_weights" ^
  --output-dir "%ROOT%output\pose_matched" ^
  --obj-output-dir "%ROOT%output\pose_matched_obj" ^
  --report-path "%ROOT%output\pose_matched\pose_match_metrics.csv" ^
  --reference "%REFERENCE_FILE%" ^
  --strength 0.65 ^
  --chain-target-strength 0.45 ^
  --max-angle-deg 35

if errorlevel 1 (
  echo.
  echo ERROR: Pose matching stage failed.
  echo Check:
  echo   %ROOT%output\pose_matched\pose_match_metrics.csv
  echo.
  pause
  exit /b 1
)

if exist "%ROOT%__pycache__" (
  rmdir /s /q "%ROOT%__pycache__"
)
if exist "%ROOT%scripts\__pycache__" (
  rmdir /s /q "%ROOT%scripts\__pycache__"
)
for /r "%ROOT%output" %%F in (*.blend[0-9]* *.obj[0-9]*) do del /q "%%F" 2>nul

echo.
echo ============================================================
echo FINISHED
echo ============================================================
echo.
echo Reduced OBJ files:
echo   %REDUCED_DIR%
echo.
echo Final posed Blender files:
echo   %ROOT%output\pose_matched
echo.
echo Final posed OBJ files:
echo   %ROOT%output\pose_matched_obj
echo.
echo Reports:
echo   %REDUCTION_REPORT%
echo   %ROOT%output\armature_weights\skeleton_report.csv
echo   %ROOT%output\pose_matched\pose_match_metrics.csv
echo.
pause
endlocal
