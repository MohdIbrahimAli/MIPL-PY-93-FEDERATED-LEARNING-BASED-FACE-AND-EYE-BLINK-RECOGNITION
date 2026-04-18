@echo off
REM Client 1 - Uses Camera 0
REM This batch file runs Client 1 with Camera 0
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python Main.py
pause
