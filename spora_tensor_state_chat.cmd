@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv\Scripts\python.exe. See docs\version-chat-local-use.md.
  if "%~1"=="" pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m scripts.spora_version_chat ^
  --integrated-checkpoint "runs\spora-revision-working-state-residual-v3\integrated.pt" ^
  --learned-revision-head "runs\research\spora-revision-span-scorer-v8\spans.pt" ^
  --learned-revision-result "runs\research\spora-revision-span-scorer-v8\result.json" ^
  --constraint-slot-router-dir "artifacts\spora-constraint-slot-router-v3" ^
  --behavior-residual "artifacts\spora-open-chat-behavior-residual-v5.pt" ^
  --behavior-router "artifacts\spora-behavior-router-v18.pt" ^
  --learned-tensor-primary %*
if errorlevel 1 (
  if "%~1"=="" pause
  exit /b 1
)
