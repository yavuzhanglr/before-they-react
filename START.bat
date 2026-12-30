@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install
py -3.12 -m venv .venv
if not errorlevel 1 goto install
python -m venv .venv
if errorlevel 1 goto failed
:install
if exist ".venv\demo-ready" goto assets
echo Installing the research and video packages for Python 3.12...
"%PY%" -m pip install --disable-pip-version-check -r requirements-extraction.txt
if errorlevel 1 goto failed
echo ready>.venv\demo-ready
:assets
"%PY%" prepare_demo.py
if errorlevel 1 goto failed
"%PY%" demo\setup_encoder.py
if errorlevel 1 goto failed
"%PY%" demo\desktop_demo.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check the error above. Use 64-bit Python 3.12 with Tk and the Python launcher.
pause
exit /b 1
