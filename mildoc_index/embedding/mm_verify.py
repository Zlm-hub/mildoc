# -*- coding: utf-8 -*-
"""M1 里程碑验证脚本：确认本地 Qwen3-VL-Embedding-2B 文本/图片嵌入可用。

验证点：
    1. 模型能从 D:/Local-model 离线加载
    2. embed_text 输出 2048 维向量（norm>0）
    3. embed_image 输出 2048 维向量（生成测试图，norm>0）
    4. 文本与图片在同一空间（相似文本 vs 测试图 余弦可区分）
    5. 单次耗时（含首次加载）

用法：
    .venv-vlm\\Scripts\\python -m mildoc_index.embedding.mm_verify
"""
import logging
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mildoc_index.embedding import mm_embedder as embedder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def _norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def _cos(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / (_norm(a) * _norm(b))


def _make_test_image(size: int = 224) -> bytes:
    """生成一张带文字/图形的测试图（纯 PIL，无外部依赖）。"""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, size - 20, size - 20], outline="red", width=6)
    d.ellipse([60, 60, 160, 160], fill="blue")
    d.text((40, 180), "MilDoc Test", fill="black")
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    print("=== M1: Qwen3-VL-Embedding-2B 本地验证 ===\n")

    t0 = time.time()
    info = embedder.model_info()
    print(f"[1] 模型加载: {time.time() - t0:.1f}s | repo={info['repo']} "
          f"device={info['device']} dtype={info['dtype']}")

    t0 = time.time()
    v_text = embedder.embed_text("退货政策是什么")
    t_text = time.time() - t0
    print(f"[2] embed_text: dim={len(v_text)} norm={_norm(v_text):.3f} 耗时={t_text:.2f}s")
    assert len(v_text) == 2048, "维度必须是 2048"
    assert _norm(v_text) > 0, "向量不能为零"

    img_bytes = _make_test_image()
    t0 = time.time()
    v_img = embedder.embed_image(img_bytes)
    t_img = time.time() - t0
    print(f"[3] embed_image: dim={len(v_img)} norm={_norm(v_img):.3f} 耗时={t_img:.2f}s")
    assert len(v_img) == 2048, "维度必须是 2048"
    assert _norm(v_img) > 0, "向量不能为零"

    v_text2 = embedder.embed_text("退换货流程说明")
    sim_tt = _cos(v_text, v_text2)
    sim_ti = _cos(v_text, v_img)
    print(f"[4] 文本-文本 余弦={sim_tt:.3f} | 文本-图片 余弦={sim_ti:.3f} "
          f"（文本间应明显高于文本-图片）")
    assert sim_tt > sim_ti, "同一空间但文本-文本相似度应高于文本-图片（可区分性）"

    print("\n=== M1 全部通过 ✅ 2048 维 / 文本+图片均可嵌入 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
