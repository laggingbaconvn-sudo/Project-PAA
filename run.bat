@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Project PAA — Autonomous AI Companion
python -u cli.py start
if errorlevel 1 pause
