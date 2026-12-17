@echo off
REM Prepara o .venv com um Python que tenha todos os pacotes. Usado pelo run_web.bat e pelo run.bat.
REM Python 3.15 ainda nao serve: o onnxruntime nao tem versao para ele.
cd /d "%~dp0"
set "PYOK=import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 14) and sys.maxsize > 2**32))"
set "MODS=import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ('fastapi', 'uvicorn', 'faster_whisper', 'sherpa_onnx', 'reportlab', 'soundcard')))"
if exist .venv (
  .venv\Scripts\python.exe -c "%PYOK%" >nul 2>nul || (
    echo O .venv foi criado com um Python que nao serve para o app. Recriando...
    rmdir /s /q .venv
  )
)
for %%v in (3.12 3.13 3.11 3.14) do if not exist .venv\Scripts\python.exe (
  py -%%v -c "%PYOK%" >nul 2>nul && echo Criando o ambiente com Python %%v... && py -%%v -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  python -c "%PYOK%" >nul 2>nul && python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo.
  echo [ERRO] Falta um Python entre 3.11 e 3.14, 64 bits. Instale o 3.12 e rode de novo:
  echo.
  echo     winget install -e --id Python.Python.3.12
  echo.
  exit /b 1
)
.venv\Scripts\python.exe -c "%MODS%" && exit /b 0
echo Instalando os pacotes. Na primeira vez sao cerca de 2 GB...
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt && exit /b 0
echo.
echo [ERRO] A instalacao dos pacotes falhou. Veja a mensagem acima.
exit /b 1
