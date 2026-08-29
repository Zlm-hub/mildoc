#!/usr/bin/env bash
# ============================================================
# MilDoc RAG 评估环境安装（Linux）
# 创建独立 venv .venv-eval 并安装 RAGAS 0.4.3 评估依赖。
# 不装进主环境 .venv，避免影响运行时后端。
# ============================================================
set -e
cd "$(dirname "$0")/.."

if [ -x ".venv-eval/bin/python" ]; then
  echo "[info] .venv-eval 已存在，跳过创建。如需重建请删除该目录后重跑。"
fi

uv venv .venv-eval
uv pip install --python .venv-eval \
  "ragas==0.4.3" \
  "langchain-core>=1.0" \
  "langchain-openai==1.1.10" \
  "langchain-community==0.4.1" \
  "pymilvus==2.6.5" \
  "python-dotenv==1.2.1" \
  "openai>=2.0" \
  "datasets>=4.0"

echo ""
echo "[done] 评估环境就绪。运行示例："
echo "  ./run_eval.sh --dataset mildoc_rag_eval/data/eval_dataset.example.json --limit 3"
