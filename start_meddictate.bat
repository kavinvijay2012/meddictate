@echo off
cd /d "%~dp0desktop"
start "" "%~dp0desktop\.venv\Scripts\pythonw.exe" -m meddictate.cli --model parakeet-v2 --idle-timeout 900 %*
