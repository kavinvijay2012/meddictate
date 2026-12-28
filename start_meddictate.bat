@echo off
cd /d "%~dp0desktop"
start "" "%~dp0desktop\.venv\Scripts\pythonw.exe" -m meddictate.cli --idle-timeout 900 %*
