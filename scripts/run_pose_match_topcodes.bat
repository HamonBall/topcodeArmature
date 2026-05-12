@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "BLENDER="
set "REFERENCE=%~1"

if not defined REFERENCE set "REFERENCE=1039A.obj"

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
  echo Blender executable was not found in the common install paths.
  echo Edit this file and set BLENDER to your blender.exe path.
  exit /b 1
)

"%BLENDER%" --background --python "%ROOT%pose_match_topcodes.py" -- ^
  --input-dir "%ROOT%input" ^
  --blend-dir "%ROOT%output\armature_weights" ^
  --output-dir "%ROOT%output\pose_matched" ^
  --obj-output-dir "%ROOT%output\pose_matched_obj" ^
  --report-path "%ROOT%output\pose_matched\pose_match_metrics.csv" ^
  --reference "%REFERENCE%" ^
  --strength 0.65 ^
  --chain-target-strength 0.45 ^
  --max-angle-deg 35

endlocal
