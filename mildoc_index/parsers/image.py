# -*- coding: utf-8 -*-
"""图片解析器：用本地 VLM（Ollama qwen3-vl）生成中文描述文本，使图片内容可被检索。

- 未配置 LOCAL_VLM_URL → 返回空文本，图片跳过（与之前行为一致）。
- 配置但调用失败（模型未拉取/服务未起）→ 同样返回空文本，静默降级，不影响其他文档。
- 服务器模式（MINERU_SERVER_URL 已配）时 MinerUParser 优先级更高，图片先走 MinerU。
"""
import logging

from .base import DocumentParser
from .vlm_client import describe_image, vlm_enabled

logger = logging.getLogger("mildoc_index.parser")

_IMAGE_TYPES = {
    "image/png", "image/jpeg", "image/jpg",
    "image/gif", "image/webp", "image/bmp",
}


class ImageParser(DocumentParser):
    """图片 → 本地 VLM 描述文本"""

    def supports(self, content_type: str) -> bool:
        return (content_type or "").lower() in _IMAGE_TYPES

    def parse(self, data: bytes) -> str:
        if not vlm_enabled():
            logger.info("未配置 LOCAL_VLM_URL，图片跳过（如需本地图片理解请配置并拉取 VL 模型）")
            return ""
        desc = describe_image(data)
        if not desc:
            return ""
        return f"【图片内容】\n{desc}"
