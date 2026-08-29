# -*- coding: utf-8 -*-
"""向量化子模块：文本 embedding（DashScope）、本地 VLM 描述、多模态 embedding（mm）。

- text.py       : EmbeddingTool —— 文本 → 向量（DashScope 兼容接口）
- vlm_client.py : 本地 VLM（Ollama qwen3-vl）图片描述（在 parsers/ 目录）
- mm_client.py  : MMEndpointClient —— 多模态 embedding HTTP 客户端（入库/检索侧调用）
- mm_embedder.py: Qwen3-VL-Embedding-2B 推理核心（仅 .venv-vlm 环境，依赖 torch）
- mm_server.py  : FastAPI 服务（仅 .venv-vlm 环境启动）
- mm_verify.py  : 模型验证脚本
"""
