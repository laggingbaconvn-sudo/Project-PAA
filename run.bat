@echo off
chcp 65001 >nul
cd /d %~dp0
title Memory Assistant

rem Standalone mode: chat works fine on its own, but long-term memory needs the
rem memory-core gateway. Start BOTH with one click: ..\start-memory-assistant.bat
powershell -NoProfile -Command "try { $null = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8420/health' -TimeoutSec 2 } catch { exit 1 }" >nul 2>&1
if errorlevel 1 echo [!] memory-core is NOT running - chat works, but nothing will be remembered. Run start-memory-assistant.bat in the repo root for full memory.

python -u server.py
pause
