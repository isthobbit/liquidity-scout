@echo off
rem Start MT5 (if needed) and the Telegram alert assistant, and restart the assistant if it stops.
rem Double-click to start. To stop: close this window.
title ICT alerts
cd /d "%~dp0.."

tasklist /FI "IMAGENAME eq terminal64.exe" | find /I "terminal64.exe" >nul
if errorlevel 1 (
    echo Starting MetaTrader 5...
    start "" "C:\Program Files\MetaTrader 5\terminal64.exe"
    echo Waiting 60 s for MT5 to connect and log in...
    timeout /t 60 /nobreak >nul
)

:loop
echo [%date% %time%] Starting alerts
".venv\Scripts\python.exe" -u scripts\run_alerts.py
echo [%date% %time%] Alerts stopped (exit code %errorlevel%). Restarting in 60 s - close this window to stop.
timeout /t 60 /nobreak >nul
goto loop
