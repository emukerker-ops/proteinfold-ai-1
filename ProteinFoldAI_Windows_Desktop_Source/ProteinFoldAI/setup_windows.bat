@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Checking Python 3.11...
py -3.11 --version
if errorlevel 1 (
  echo Python 3.11 was not found. Install Python 3.11 and enable the Python Launcher.
  pause
  exit /b 1
)

echo [2/4] Creating virtual environment...
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
if errorlevel 1 goto :failed

echo [3/4] Installing CPU-only PyTorch...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed

echo [4/4] Installing project dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Setup complete. Put the trained checkpoint in checkpoints\ then run run_app.bat.
pause
exit /b 0

:failed
echo Setup failed. Read the error above and check your Python/network connection.
pause
exit /b 1
