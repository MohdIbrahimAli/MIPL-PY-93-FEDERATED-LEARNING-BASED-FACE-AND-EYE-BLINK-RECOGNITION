@echo off
REM Generic Client Launcher
REM This batch file allows you to run any client instance
REM The client will prompt you to enter Client ID and Camera ID when started
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python Main.py
pause
