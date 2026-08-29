# -*- coding: utf-8 -*-
"""本地 VLM（Ollama，OpenAI 兼容接口）客户端：给图片生成中文描述文本。

用途：图片入库时调用本地视觉模型（如 qwen3-vl）生成描述，使图片内容可被文本检索命中。

配置（mildoc_index/.env）：
    LOCAL_VLM_URL     Ollama OpenAI 兼容地址，默认 http://127.0.0.1:11434/v1
    LOCAL_VLM_MODEL   视觉模型名，默认 qwen3-vl:4b（RTX 4060 8GB 可跑，Q4 约 4GB）

设计：未配置 / 模型不存在 / 调用失败 → 返回空字符串，调用方静默降级，
不影响现有文本解析链路（图片只是跳过，不会报错中断入库）。
"""
import base64
import logging
import os
from typing import Optional

import requests

logger = logging.getLogger("mildoc_index.vlm")

DEFAULT_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen3-vl:4b"

_PROMPT = (
    "请用中文简要描述这张图片的内容，重点包括：图片中的文字信息（逐条列出）、"
    "图表/表格/产品/人物/场景等主体及其关键特征。200 字以内，纯文本。"
)


def vlm_enabled() -> bool:
    """是否启用了本地 VLM（配置了 LOCAL_VLM_URL 即视为启用）。"""
    return bool(os.getenv("LOCAL_VLM_URL"))


def _sniff_mime(data: bytes) -> str:
    """按文件头嗅探图片 MIME 类型（parse() 接口不传 content_type）。"""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return "image/png"  # 兜底（Ollama 对常见格式都能解）


def describe_image(data: bytes, mime_type: str = "") -> str:
    """调用本地 VLM 生成图片描述。

    Args:
        data: 图片二进制
        mime_type: 图片 MIME（空则自动嗅探）

    Returns:
        str: 描述文本；失败返回 ""（调用方静默降级）
    """
    url = (os.getenv("LOCAL_VLM_URL") or DEFAULT_URL).rstrip("/")
    model = os.getenv("LOCAL_VLM_MODEL") or DEFAULT_MODEL
    if not mime_type:
        mime_type = _sniff_mime(data)

    if len(data) > 15 * 1024 * 1024:
        logger.warning("图片过大(%d MB)，跳过 VLM 描述（上限 15MB）", len(data) / 1024 / 1024)
        return ""

    b64 = base64.b64encode(data).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                {"type": "text", "text": _PROMPT},
            ],
        }],
        "max_tokens": 2048,  # qwen3-vl 思考模式先占 token，512 会被吃光导致空返回（实测）
        "temperature": 0.1,
        "stream": False,
    }

    try:
        resp = requests.post(f"{url}/chat/completions", json=payload, timeout=180)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        if content:
            logger.info("本地 VLM 描述成功: %d 字符", len(content))
            return content
        logger.warning("本地 VLM 返回空描述")
        return ""
    except Exception as e:  # noqa: BLE001
        logger.warning("本地 VLM 调用失败（图片跳过，不影响入库）: %s", e)
        return ""
