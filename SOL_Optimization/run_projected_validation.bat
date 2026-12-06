@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 tools\run_projected_validation.py %*
) else (
  python -X utf8 tools\run_projected_validation.py %*
)
exit /b %errorlevel%
