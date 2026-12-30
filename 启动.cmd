@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ===============================================
echo  审计领域 RAG 系统 - 演示界面启动
echo ===============================================

set "PYEXE="
if exist ".venv\Scripts\python.exe" (
    set "PYEXE=%~dp0.venv\Scripts\python.exe"
    echo [OK] 使用交付目录内虚拟环境 .venv
) else if exist "..\.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0..\.venv\Scripts\python.exe"
    echo [OK] 使用上级目录虚拟环境 ..\.venv
)

if not defined PYEXE (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [错误] 未找到 Python。请先安装 Python 3.12 并执行 pip install -r requirements.txt
        pause
        exit /b 1
    )
    set "PYEXE=python"
    echo [INFO] 未找到 .venv，回退使用系统 Python
)

"%PYEXE%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
    echo [错误] 当前 Python 环境未安装 streamlit：%PYEXE%
    echo 请使用 Python 3.12 创建虚拟环境后安装依赖：
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

"%PYEXE%" -m streamlit run app\streamlit_app.py --server.showEmailPrompt false --browser.gatherUsageStats false
if errorlevel 1 (
    echo [错误] 启动失败，请查看上方报错信息
    pause
)
