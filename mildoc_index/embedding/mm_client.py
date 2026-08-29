# -*- coding: utf-8 -*-
"""多模态 embedding HTTP 客户端（供 mildoc_index 入库侧 / rag_query 检索侧调用）。

用法：
    from mildoc_index.embedding.mm_client import MMEndpointClient
    mm = MMEndpointClient()            # 默认 http://127.0.0.1:8100
    vec = mm.embed_text("退货政策是什么")   # -> [2048] float list
    vec = mm.embed_image(img_bytes)        # -> [2048] float list

服务不可用/调用失败 → 抛异常，由调用方按「多模态降级」策略处理（回退纯文本检索）。
"""
import logging
import os
from typing import List, Optional

import requests

logger = logging.getLogger("mildoc_index.mm_client")

DEFAULT_BASE = "http://127.0.0.1:8100"


class MMEndpointClient:
    def __init__(self, base_url: Optional[str] = None, timeout: float = 120.0):
        self.base_url = (base_url or os.getenv("MM_EMBED_URL") or DEFAULT_BASE).rstrip("/")
        self.timeout = timeout

    def embed_text(self, text: str) -> List[float]:
        resp = requests.post(
            f"{self.base_url}/embed_text",
            json={"text": text}, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["vector"]

    def embed_image(self, image_bytes: bytes, filename: str = "image") -> List[float]:
        resp = requests.post(
            f"{self.base_url}/embed_image",
            files={"file": (filename, image_bytes)}, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["vector"]

    def health(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def info(self) -> dict:
        resp = requests.get(f"{self.base_url}/info", timeout=10)
        resp.raise_for_status()
        return resp.json()
