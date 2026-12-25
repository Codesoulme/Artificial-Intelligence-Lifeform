@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=python"
if exist "..\..\.venv\Scripts\python.exe" set "PY=..\..\.venv\Scripts\python.exe"
if defined SPORA_PYTHON set "PY=%SPORA_PYTHON%"
set "OUT=%TEMP%\SPORA-116201-%RANDOM%-%RANDOM%"
"%PY%" -B "%~dp0run.py" "%OUT%" --seed 116201
if errorlevel 1 goto failed
echo Saved "%OUT%\report.json"
pause
exit /b 0
:failed
echo Check Python, NumPy and the error above.
pause
exit /b 1
