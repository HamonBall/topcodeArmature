@echo off
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI\"
set "SOURCE=%ROOT%smpl\models"
set "BOJA=%ROOT%third_party\SMPL-Fitting"
set "TARGET=%BOJA%\data\body_models\smpl"
set "PRIOR=%BOJA%\data\prior"

if not exist "%SOURCE%\basicmodel_m_lbs_10_207_0_v1.1.0.pkl" (
  echo Missing SMPL male model in "%SOURCE%"
  exit /b 1
)

if not exist "%SOURCE%\basicmodel_f_lbs_10_207_0_v1.1.0.pkl" (
  echo Missing SMPL female model in "%SOURCE%"
  exit /b 1
)

if not exist "%SOURCE%\basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl" (
  echo Missing SMPL neutral model in "%SOURCE%"
  exit /b 1
)

if not exist "%BOJA%" (
  echo Boja SMPL-Fitting repo not found:
  echo   "%BOJA%"
  echo Clone it there before running this script.
  exit /b 1
)

if not exist "%TARGET%" mkdir "%TARGET%"

copy /Y "%SOURCE%\basicmodel_m_lbs_10_207_0_v1.1.0.pkl" "%TARGET%\SMPL_MALE.pkl" >nul
copy /Y "%SOURCE%\basicmodel_f_lbs_10_207_0_v1.1.0.pkl" "%TARGET%\SMPL_FEMALE.pkl" >nul
copy /Y "%SOURCE%\basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl" "%TARGET%\SMPL_NEUTRAL.pkl" >nul

echo SMPL model files prepared for Boja:
echo   "%TARGET%\SMPL_MALE.pkl"
echo   "%TARGET%\SMPL_FEMALE.pkl"
echo   "%TARGET%\SMPL_NEUTRAL.pkl"

if not exist "%PRIOR%\gmm_08.pkl" (
  echo.
  echo Note: gmm_08.pkl was not found in "%PRIOR%".
  echo If the Boja fitter requires the pose prior, put it there too.
)

endlocal
