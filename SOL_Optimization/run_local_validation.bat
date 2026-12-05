@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "SOL_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "SOL_PYTHON=.venv\Scripts\python.exe"
"%SOL_PYTHON%" -c "import mph,numpy,scipy,h5py,psutil,matplotlib" >nul 2>&1
if errorlevel 1 (
    call setup.bat
    if errorlevel 1 exit /b 1
    set "SOL_PYTHON=.venv\Scripts\python.exe"
)
"%SOL_PYTHON%" -X utf8 run.py all --config configs/local_validation.json
set "SOL_STATUS=%ERRORLEVEL%"
echo.
echo Finished with status %SOL_STATUS%. See the printed report.html path.
echo Status 2 means a validation finding or deliberately limited scope; it is not an optimized result.
pause
exit /b %SOL_STATUS%
