@echo off
REM JARVIS: create the virtualenv, install dependencies and start the server.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating .venv
    python -m venv .venv
    if errorlevel 1 goto :fail
)

call ".venv\Scripts\activate.bat"

echo [setup] Installing dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 goto :fail

if not exist ".env" (
    copy /Y ".env.example" ".env" >nul
    echo [setup] Created .env from .env.example - add your API keys before chatting.
)

set "PYTHONUTF8=1"
python main.py
exit /b %errorlevel%

:fail
echo [error] Setup failed. Review the messages above.
exit /b 1
