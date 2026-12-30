@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto folder_error
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PY=.venv\Scripts\python.exe"
set "CHECK=import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 else 1)"
echo Before They React - Full CPU reproduction
echo [1/3] Checking for 64-bit Python 3.12...
if not exist "reproduce.py" goto incomplete
if not exist "requirements.txt" goto incomplete
if not exist "data\motion.npz" goto incomplete
if not exist "reference\benchmark.json" goto incomplete
if exist "%PY%" goto check_env
py -3.12 -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto check_env
:fallback
python -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed
:check_env
"%PY%" -c "%CHECK%"
if errorlevel 1 goto bad_env
echo [2/3] Installing or checking required packages. First setup needs internet.
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
echo [3/3] Retraining models, generating figures and testing results.
echo This may take several minutes. Please keep this window open.
"%PY%" -u reproduce.py --train
if errorlevel 1 goto failed
echo.
echo SUCCESS - Training, tests and comparison with the archived results passed.
echo See the output path above for the new results.
popd
pause
exit /b 0
:incomplete
echo Missing project files. Extract the entire repository before running this file.
goto failed
:missing_python
echo Install 64-bit Python 3.12 with pip and the Python launcher from python.org.
echo Then double-click reproduce.bat again.
goto failed
:bad_env
echo The local .venv is incompatible. Use a fresh extraction with 64-bit Python 3.12.
:failed
echo.
echo Reproduction did not complete successfully. Check the messages above.
popd
pause
exit /b 1
:folder_error
echo Cannot open the project folder. Extract the ZIP to a writable local folder.
pause
exit /b 1
