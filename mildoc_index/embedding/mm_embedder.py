# -*- coding: utf-8 -*-
"""Qwen3-VL-Embedding-2B 本地嵌入核心（mildoc_index.embedding.mm_embedder）。

- 模型：Qwen/Qwen3-VL-Embedding-2B（本地缓存 D:/Local-model，离线加载）
- 输入：文本 或 图片（bytes）
- 输出：2048 维 float 向量（文本/图片同一空间）
- 池化：last_hidden_state 按 attention_mask 做 mean pooling（官方推荐方式）
"""
import io
import logging
import os
import time
from typing import List, Optional

import torch
from PIL import Image

logger = logging.getLogger("mildoc_index.mm_embedder")

# 模型本地缓存根（用户模型库）。snapshot 哈希会自动解析，无需硬编码。
# 注意：新版 huggingface_hub 默认在 HF_HOME/hub/ 找 models--xxx；但用户的缓存
# 直接放在 HF_HOME 根（没有 hub/ 子层），所以用 HF_HUB_CACHE 显式指定。
MODEL_REPO = os.getenv("MM_MODEL_REPO", "Qwen/Qwen3-VL-Embedding-2B")
HF_CACHE_ROOT = os.getenv("MM_HF_HOME", "D:/Local-model")

os.environ.setdefault("HF_HUB_CACHE", HF_CACHE_ROOT)
os.environ.setdefault("HF_HOME", HF_CACHE_ROOT)  # 兼容旧版布局
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# 检索指令前缀（可配置；Qwen3-VL-Embedding 官方推荐的统一指令）。
# query 与 passage 用同一指令，保证两侧在同一空间；后续可按质量调优。
INSTRUCTION = os.getenv(
    "MM_EMBED_INSTRUCTION",
    "Instruct: Given a web search query, retrieve relevant passages that answer the query.",
)

_model = None
_processor = None
_loaded = False


def _resolve_device() -> str:
    """解析目标设备：auto（默认，有 CUDA 用 CUDA 否则 CPU）/ cuda / cpu。"""
    pref = os.getenv("MM_DEVICE", "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("MM_DEVICE=cuda 但 CUDA 不可用，回退 cpu")
        return "cpu"
    # auto
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_loaded() -> None:
    """懒加载模型（首次调用约 30-60s）。

    设备策略：
    - auto：检测到 CUDA 则上 GPU，否则回退 CPU（默认，长期最优）。
    - 显式 .to(device) 而非 device_map="auto"：单卡无需 accelerate，
      且避免 device_map 在单卡时把 _model.device 变成 DeviceMap 导致 .to 失败。
    - dtype 始终 bf16：CPU 省内存（避免 float32 8GB 段错误）；GPU 上 bf16 与 CPU
      数值一致，已入库的 CPU-bf16 图片向量空间不变，检索不失效。
    """
    global _model, _processor, _loaded
    if _loaded:
        return
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    t0 = time.time()
    device = _resolve_device()
    logger.info("加载模型 %s (device=%s, dtype=bf16)...", MODEL_REPO, device)
    _model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if device != "cpu":
        _model.to(device)
        logger.info("已加载到 GPU: %s", torch.cuda.get_device_name(0))
    _model.eval()
    _processor = AutoProcessor.from_pretrained(MODEL_REPO)
    _loaded = True
    gpu_mem = ""
    if device != "cpu":
        gpu_mem = f" 显存占用={torch.cuda.memory_allocated()/1024**3:.2f}GB"
    logger.info("模型加载完成: %.1fs (device=%s%s)", time.time() - t0, device, gpu_mem)


def _pool(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """mean pooling：对非 padding token 取平均 → [batch, 2048]。"""
    mask = attention_mask.unsqueeze(-1).expand(hidden_state.size()).float()
    pooled = (hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return pooled


def _embed(messages: List[dict]) -> List[float]:
    _ensure_loaded()
    from qwen_vl_utils import process_vision_info

    text = _processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = _processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(_model.device)
    with torch.no_grad():
        # Qwen3VLForConditionalGeneration 是 causal LM，需显式请求 hidden_states
        # 取最后一层 hidden state，再按 attention_mask 做 mean pooling
        outputs = _model(**inputs, output_hidden_states=True)
    hidden = outputs.hidden_states[-1]  # tuple，最后一层 [batch, seq, hidden]
    vec = _pool(hidden, inputs["attention_mask"])
    return vec.squeeze(0).cpu().float().numpy().tolist()


def embed_text(text: str) -> List[float]:
    """文本 → 2048 维向量（检索侧/入库侧通用）。"""
    if not text or not text.strip():
        raise ValueError("text 不能为空")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": f"{INSTRUCTION}\nQuery: {text.strip()}"},
    ]}]
    return _embed(messages)


def embed_image(image_bytes: bytes) -> List[float]:
    """图片 bytes → 2048 维向量（与文本同一空间）。"""
    if not image_bytes:
        raise ValueError("image_bytes 不能为空")
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": INSTRUCTION},
    ]}]
    return _embed(messages)


def model_info() -> dict:
    """模型元信息（dim/device/repo）。"""
    _ensure_loaded()
    return {
        "repo": MODEL_REPO,
        "dim": 2048,
        "device": str(_model.device),
        "dtype": str(_model.dtype),
    }
