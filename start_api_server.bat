@echo off
setlocal

set "PROJECT_HOME=%~dp0"
for %%I in ("%PROJECT_HOME%") do set "PROJECT_HOME=%%~fI"

cd /d "%PROJECT_HOME%"

if not exist "%PROJECT_HOME%\.venv\Scripts\python.exe" (
    echo Python venv not found: "%PROJECT_HOME%\.venv\Scripts\python.exe"
    echo Please create or restore the project virtual environment first.
    exit /b 1
)

set USE_TF=0
set USE_FLAX=0
set TRANSFORMERS_NO_TF=1

echo Starting SeeThrough API server...
echo Local: http://127.0.0.1:7860
echo LAN:   http://192.168.0.183:7860
echo.

"%PROJECT_HOME%\.venv\Scripts\python.exe" -m uvicorn app.server.main:app --host 0.0.0.0 --port 7860 %*
