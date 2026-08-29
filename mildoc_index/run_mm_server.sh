#!/usr/bin/env bash
# MilDoc 多模态 Embedding 服务启动（Linux）
set -e
cd "$(dirname "$0")/.."
if [ ! -x ".venv-vlm/bin/python" ]; then
  echo "[error] 未找到 .venv-vlm，请先安装（见 README）"
  exit 1
fi
exec ".venv-vlm/bin/python" -m mildoc_index.embedding.mm_server --host 127.0.0.1 --port 8100
