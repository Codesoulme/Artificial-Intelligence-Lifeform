@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=python"
if exist "..\..\..\..\..\.venv\Scripts\python.exe" set "PY=..\..\..\..\..\.venv\Scripts\python.exe"
if exist "..\..\.venv\Scripts\python.exe" set "PY=..\..\.venv\Scripts\python.exe"
if defined SPORA_PYTHON set "PY=%SPORA_PYTHON%"
"%PY%" -B "%~dp0demonstrate.py" --arm switch
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Check Python, NumPy and the error above.
pause
exit /b 1
