@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto :python_error
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto :error
"%PY%" -m pip check
if errorlevel 1 goto :error
"%PY%" restore_weights.py
if errorlevel 1 goto :error
"%PY%" scripts\prepare_benchmarks.py
if errorlevel 1 goto :error
"%PY%" check_environment.py
if errorlevel 1 goto :error
echo Setup complete. Start run_app.bat
pause
exit /b 0
:python_error
echo Install 64-bit Python 3.12 with the Windows Python launcher.
:error
echo Setup could not finish. Check the message above before starting GridShield.
pause
exit /b 1
