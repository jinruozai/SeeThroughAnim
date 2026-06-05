@echo off
setlocal

set "PROJECT_HOME=%~dp0..\.."
for %%I in ("%PROJECT_HOME%") do set "PROJECT_HOME=%%~fI"

cd /d "%PROJECT_HOME%"
set USE_TF=0
set USE_FLAX=0
set TRANSFORMERS_NO_TF=1

"%PROJECT_HOME%\.venv\Scripts\python.exe" -m uvicorn app.server.main:app --host 127.0.0.1 --port 7860 %*
