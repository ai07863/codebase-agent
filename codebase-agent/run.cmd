@echo off
cd /d "%~dp0"
rem Only enable HuggingFace offline mode when a local model cache already exists
if exist "%USERPROFILE%\.cache\huggingface\hub\models--*" (
  set HF_HUB_OFFLINE=1
  set TRANSFORMERS_OFFLINE=1
)

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  for /f "delims=" %%I in ('where python 2^>nul') do if not defined PY set "PY=%%I"
)
if not defined PY set "PY=python"

if not defined CLOUDFLARE_TUNNEL set "CLOUDFLARE_TUNNEL=image-agent"
rem start the Cloudflare tunnel if cloudflared is installed and not already running
powershell -NoProfile -Command "$cf = Get-Command cloudflared -ErrorAction SilentlyContinue; if (-not $cf -and (Test-Path 'C:\Program Files (x86)\cloudflared\cloudflared.exe')) { $cf = 'C:\Program Files (x86)\cloudflared\cloudflared.exe' } elseif ($cf) { $cf = $cf.Source }; if ($cf -and -not (Get-Process cloudflared -ErrorAction SilentlyContinue)) { Start-Process $cf -ArgumentList 'tunnel','run',$env:CLOUDFLARE_TUNNEL -WindowStyle Hidden }"

powershell -NoProfile -Command "exit (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Measure-Object).Count"
if not "%errorlevel%"=="0" goto already_running

"%PY%" -m uvicorn web.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
goto :eof

:already_running
echo.
echo  8000 port already has a running service; skipping app start.
echo  Open: http://127.0.0.1:8000/ui/
echo.