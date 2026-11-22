@echo off
setlocal
cd /d "%~dp0"
title LectureMind
echo.
echo  ===============================================
echo     LectureMind - one-click start
echo  ===============================================
echo.

REM ---- 1. Python 3.9-3.12 (3.11 recommended). Uses the "py" launcher if available ----
set "PY="
py -3.11 --version >nul 2>nul && set "PY=py -3.11"
if not defined PY py -3.12 --version >nul 2>nul && set "PY=py -3.12"
if not defined PY py -3.10 --version >nul 2>nul && set "PY=py -3.10"
if not defined PY python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul && set "PY=python"
if not defined PY (
  echo [ERROR] Python 3.11 was not found. Your current Python is too old or too new:
  python --version 2>nul
  echo         Install Python 3.11 from https://www.python.org/downloads/release/python-3119/
  echo         Choose "Windows installer 64-bit" and tick "Add python.exe to PATH".
  echo         Then double-click START_HERE.bat again.
  pause
  exit /b 1
)
echo Using Python:
%PY% --version

REM ---- 2. FFmpeg (needed to read the audio from videos) ----
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo [INFO] FFmpeg was not found. Installing it with winget...
  winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
  echo.
  echo [INFO] FFmpeg installed. CLOSE this window and double-click START_HERE.bat again.
  pause
  exit /b 1
)

REM ---- 3. Ollama: free local AI model, no API key needed ----
where ollama >nul 2>nul
if errorlevel 1 (
  echo [INFO] Ollama was not found. Installing it with winget...
  winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
  echo.
  echo [INFO] Ollama installed. CLOSE this window and double-click START_HERE.bat again.
  pause
  exit /b 1
)
ollama list >nul 2>nul
if errorlevel 1 (
  start "Ollama" /min ollama serve
  timeout /t 5 >nul
)
echo [INFO] Checking the local AI model llama3.2:3b - first time downloads about 2 GB...
ollama pull llama3.2:3b
if errorlevel 1 echo [WARN] Could not download the model now. Answers will fail until it is downloaded.

REM ---- 4. Virtual environment + packages, first run only ----
REM remove an old .venv that was made with a too-old Python, e.g. 3.8
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,9) else 1)" >nul 2>nul
  if errorlevel 1 (
    echo [INFO] Removing old .venv made with an unsupported Python...
    rmdir /s /q .venv
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
  if exist ".venv\installed.flag" del ".venv\installed.flag"
)
call ".venv\Scripts\activate.bat"

if not exist ".venv\installed.flag" (
  echo [2/4] Installing packages. First time only, takes about 5-10 minutes...
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  if errorlevel 1 goto :fail
  echo ok> ".venv\installed.flag"
) else (
  echo [2/4] Packages already installed.
)

REM ---- 5. Settings file ----
if not exist ".env" copy ".env.example" ".env" >nul
echo [3/4] Settings ready - no API key needed.

REM ---- 6. Start the server and open the browser ----
echo [4/4] Starting LectureMind at http://127.0.0.1:8000
echo       Keep this window open. Press Ctrl+C to stop.
echo       The first lecture is slower: Whisper and the embedding models download once.
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. Scroll up to see the error message.
echo         Tip: use Python 3.11 or 3.12 - some ML packages are not ready for newer versions.
pause
exit /b 1
