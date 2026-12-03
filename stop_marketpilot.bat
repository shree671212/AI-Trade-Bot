@echo off
title MarketPilot AI - Shutdown
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_marketpilot.ps1"
pause
