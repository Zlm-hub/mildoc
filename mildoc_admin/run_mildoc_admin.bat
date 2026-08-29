@echo off
chcp 65001 >nul
REM ============================================================
REM MilDoc 管理后台启动（Windows）
REM FastAPI 后端：用 uvicorn 启动（Windows 原生支持，无需 gunicorn）
REM 端口：8800
REM ============================================================
cd /d "%~dp0.."
uv run uvicorn mildoc_admin.admin_app:app --host 0.0.0.0 --port 8800
