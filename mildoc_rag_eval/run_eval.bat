@echo off
chcp 65001 >nul
REM ============================================================
REM MilDoc RAG 评估一键运行（Windows）
REM 用法: run_eval.bat --dataset ... [--limit N] [--metrics ...] [--no-predict]
REM 示例: run_eval.bat --dataset mildoc_rag_eval\data\eval_dataset.example.json --limit 3
REM ============================================================
cd /d "%~dp0.."
if not exist ".venv-eval\Scripts\python.exe" (
    echo [error] 未找到 .venv-eval，请先运行 mildoc_rag_eval\setup_eval.bat
    exit /b 1
)
".venv-eval\Scripts\python.exe" -m mildoc_rag_eval.main %*
