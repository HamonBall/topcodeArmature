@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "BLENDER="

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

"%BLENDER%" --background --python "%ROOT%skeleton.py" -- ^
  --input-dir "%ROOT%input" ^
  --output-dir "%ROOT%output\armature_smpl_weights" ^
  --obj-output-dir "%ROOT%output\rigged_obj" ^
  --report-path "%ROOT%output\armature_smpl_weights\skeleton_report.csv" ^
  --weight-method legacy

endlocal
