@echo off
cd /d "%~dp0"
echo Starting Caves3D...
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    echo Please install Python or add it to PATH.
    pause
    exit /b 1
)

python app.py
if errorlevel 1 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
)