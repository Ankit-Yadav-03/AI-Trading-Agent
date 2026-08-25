@echo off
REM ── AI Trading Agent — Windows Startup Script ──
REM Run this from the project root after completing setup.

echo.
echo =====================================================
echo   AI Trading Agent
echo =====================================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.11+ from python.org
    pause
    exit /b 1
)

REM Check .env
if not exist ".env" (
    echo ERROR: .env not found. Copy .env.example to .env and fill in your values.
    pause
    exit /b 1
)

REM Check venv
if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
    call venv\Scripts\activate.bat
    echo Installing dependencies...
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate.bat
)

REM Start server
echo Starting server on http://localhost:8000
echo Press Ctrl+C to stop.
echo.
uvicorn main:app --host 0.0.0.0 --port 8000 --log-level info

pause
