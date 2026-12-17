@echo off
REM Interface web local: http://127.0.0.1:8765
setlocal
cd /d "%~dp0"
call _env.bat || (pause & exit /b 1)
.venv\Scripts\python.exe web.py
pause
