@echo off
REM Interface web local: http://127.0.0.1:8765
setlocal
cd /d "%~dp0"
if not exist .venv (
  py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || (echo [ERRO] Instale o Python 3.12 64-bit. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -c "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ('fastapi', 'uvicorn', 'faster_whisper', 'sherpa_onnx', 'reportlab', 'soundcard')))" || pip install -r requirements.txt
python web.py
pause
