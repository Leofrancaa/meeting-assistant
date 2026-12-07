@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
  echo [ERRO] Python nao encontrado. Instale Python 3.11 ou 3.12 64-bit ^(python.org^).
  pause & exit /b 1
)

if not exist .venv (
  py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3 -m venv .venv
)
call .venv\Scripts\activate.bat

python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller
if errorlevel 1 ( echo [ERRO] pip install falhou & pause & exit /b 1 )

pyinstaller --noconfirm --clean meeting_assistant.spec
if errorlevel 1 ( echo [ERRO] Build falhou & pause & exit /b 1 )

REM copia modelos baixados (models\) para junto do exe — o build apaga a pasta dist a cada execucao
if exist models (
  robocopy models dist\MeetingAssistant\models /E /NFL /NDL /NJH /NJS >nul
  echo Modelos copiados para dist\MeetingAssistant\models
)

echo.
echo Pronto: dist\MeetingAssistant\MeetingAssistant.exe
echo Copie a pasta dist\MeetingAssistant inteira para o notebook.
pause
