@echo off
chcp 65001 >nul
title KGPathSearch 知识图谱多跳推理演示系统
cd /d "%~dp0"

echo ============================================
echo   KGPathSearch  -  知识图谱多跳推理演示系统
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 python，请先安装 Python 3.8+ 并加入 PATH。
    pause
    exit /b 1
)

echo [1/2] 正在启动后端服务 http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000

echo [2/2] 服务运行中，关闭本窗口即可停止。
echo.
python backend\app.py

pause
