@echo off
setlocal
cd /d "%~dp0"
echo ===============================================
echo   Audit RAG System - Streamlit Demo Launcher
echo   (Interface inside browser is in Chinese)
echo ===============================================

set "PYEXE="
if exist ".venv\Scripts\python.exe" (
    set "PYEXE=%~dp0.venv\Scripts\python.exe"
    echo [OK] Using local virtualenv .venv
) else if exist "..\.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0..\.venv\Scripts\python.exe"
    echo [OK] Using parent directory virtualenv ..\.venv
)

if not defined PYEXE (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python not found. Please install Python 3.12 first.
        pause
        exit /b 1
    )
    set "PYEXE=python"
    echo [INFO] No .venv found, falling back to system python
)

"%PYEXE%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] streamlit is NOT installed in: %PYEXE%
    echo Please create a Python 3.12 venv and install requirements:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting Streamlit at http://localhost:8501 ...
echo (Close this window or press Ctrl+C to stop the server)
"%PYEXE%" -m streamlit run app\streamlit_app.py --server.showEmailPrompt false --browser.gatherUsageStats false
if errorlevel 1 (
    echo [ERROR] Streamlit exited with an error. See messages above.
    pause
)
