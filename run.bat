@echo off
chcp 65001 >nul
cd /d %~dp0
title Project PPA — Autonomous AI Assistant

echo ========================================================
echo   Project PPA: Autonomous AI Companion
echo   - Native Neuromorphic 3-Tier Memory Engine: ONLINE
echo   - Gatekeeper Front-Door Ingestion: ACTIVE
echo   - Standalone Browser & Trusted Clock: READY
echo ========================================================

python -u server.py
pause
