@echo off
REM Versao antiga, em janela. A interface atual e a run_web.bat.
setlocal
cd /d "%~dp0"
call _env.bat || (pause & exit /b 1)
.venv\Scripts\python.exe app.py
pause
