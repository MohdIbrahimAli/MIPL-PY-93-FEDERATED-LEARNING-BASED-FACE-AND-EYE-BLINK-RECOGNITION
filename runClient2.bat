@echo off
REM Client 2 - Uses Camera 1
REM This batch file runs Client 2 with Camera 1
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python Main.py
pause
