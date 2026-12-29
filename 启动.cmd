@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ===============================================
echo  审计领域 RAG 系统 - 演示界面启动
echo ===============================================
if exist ".venv\Scripts\python.exe" (
    echo [OK] 使用项目内虚拟环境 .venv
    ".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
    goto :eof
)
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Python。请先安装 Python 3.12 并执行 pip install -r requirements.txt
    pause
    exit /b 1
)
echo [INFO] 使用系统 Python
python -m streamlit run app\streamlit_app.py
if errorlevel 1 (
    echo [错误] 启动失败，请确认已执行 pip install -r requirements.txt
    pause
)
