#!/usr/bin/env bash
# ============================================================
# MilDoc RAG 评估一键运行（Linux）
# 用法: ./run_eval.sh --dataset ... [--limit N] [--metrics ...] [--no-predict]
# ============================================================
cd "$(dirname "$0")/.."
if [ ! -x ".venv-eval/bin/python" ]; then
  echo "[error] 未找到 .venv-eval，请先运行 mildoc_rag_eval/setup_eval.sh"
  exit 1
fi
exec ".venv-eval/bin/python" -m mildoc_rag_eval.main "$@"
