@echo off
chcp 65001 >nul
REM ============================================================
REM MilDoc multimodal embedding service launcher (Windows)
REM requires .venv-vlm (torch + transformers + qwen-vl-utils)
REM default port 8100
REM ============================================================
cd /d "%~dp0.."
if not exist ".venv-vlm\Scripts\python.exe" (
    echo [error] .venv-vlm not found, install first:
    echo   uv venv .venv-vlm ^&^& uv pip install --python .venv-vlm torch transformers qwen-vl-utils accelerate pillow fastapi uvicorn numpy
    exit /b 1
)
".venv-vlm\Scripts\python.exe" -m mildoc_index.embedding.mm_server --host 127.0.0.1 --port 8100
