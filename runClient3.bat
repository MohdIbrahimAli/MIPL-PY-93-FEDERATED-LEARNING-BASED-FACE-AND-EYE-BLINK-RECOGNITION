@echo off
REM Client 3 - Uses Camera 2
REM This batch file runs Client 3 with Camera 2
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python Main.py
pause
