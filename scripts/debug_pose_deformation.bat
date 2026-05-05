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
  exit /b 1
)

if "%~1"=="" (
  echo Usage:
  echo   scripts\debug_pose_deformation.bat output\armature_smooth\1007A.blend
  exit /b 1
)

for %%F in ("%~1") do set "STEM=%%~nF"

"%BLENDER%" --background --python "%ROOT%scripts\debug_pose_deformation.py" -- ^
  --blend "%~1" ^
  --output-dir "%ROOT%output\deformation_debug\%STEM%"

endlocal
