@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Checking Python 3.11...
py -3.11 --version
if errorlevel 1 (
  echo Python 3.11 is required to build the Windows application.
  pause
  exit /b 1
)

echo [2/4] Creating build environment...
if not exist .build-venv\Scripts\python.exe py -3.11 -m venv .build-venv
.build-venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo [3/4] Installing CPU PyTorch and build dependencies...
.build-venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed
.build-venv\Scripts\python.exe -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :failed

echo [4/4] Building ProteinFoldAI desktop application...
.build-venv\Scripts\python.exe -m PyInstaller --noconfirm --clean ProteinFoldAI.spec
if errorlevel 1 goto :failed

echo.
echo BUILD COMPLETE!
echo Run: dist\ProteinFoldAI\ProteinFoldAI.exe
echo You can zip the entire dist\ProteinFoldAI folder for distribution.
pause
exit /b 0

:failed
echo Build failed. Check the error above.
pause
exit /b 1
