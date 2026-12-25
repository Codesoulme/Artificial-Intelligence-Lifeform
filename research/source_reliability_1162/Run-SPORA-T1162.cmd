@echo off
setlocal
cd /d "%~dp0"
set "SPORA_LEAD=%CD%"
set "OUT=journey_runs\demo116201-%RANDOM%-%RANDOM%"
"D:\SPORA\.venv\Scripts\python.exe" -B "%CD%\research\source_reliability_1162\run.py" "%OUT%" --seed 116201
if errorlevel 1 goto failed
echo Saved %OUT%\report.json
pause
exit /b 0
:failed
echo Run stopped. Check the log above.
pause
exit /b 1

