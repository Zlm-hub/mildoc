@echo off
chcp 65001 >nul
REM ============================================================
REM MilDoc 企业微信回调启动（Windows）
REM FastAPI 后端：用 uvicorn 启动（cwd=本目录，wxkf 本地模块按相对导入）
REM 端口：8801
REM ============================================================
cd /d "%~dp0"
uv run uvicorn wxkf_callback_app:app --host 0.0.0.0 --port 8801
