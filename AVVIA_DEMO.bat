@echo off
cd /d "%~dp0"
if exist ".venv312\Scripts\python.exe" (
    ".venv312\Scripts\python.exe" visual_iso.py
) else if exist "%USERPROFILE%\Desktop\ProgettoIA\.venv312\Scripts\python.exe" (
    "%USERPROFILE%\Desktop\ProgettoIA\.venv312\Scripts\python.exe" visual_iso.py
) else (
    py -3.12 visual_iso.py
)
if errorlevel 1 pause
