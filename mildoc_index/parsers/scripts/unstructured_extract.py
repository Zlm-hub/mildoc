# -*- coding: utf-8 -*-
"""unstructured hi_res PDF 提取脚本（在 UNSTRUCTURED_PYTHON 指定环境运行）。

对标 LlamaIndex `partition_pdf(strategy='hi_res')` 的完整能力：
- **视觉图区**：版面检测模型从页面渲染识别图片区域并裁剪（矢量/字形化配图全覆盖）
- **表格识别**：infer_table_structure=True 结构化表格内容（Table 元素文本）
- **OCR 文本**：languages=['chi_sim'] 中文 OCR（扫描件无原生文本时的兜底）

文本策略由 MilDoc 侧决定（PyMuPDF 优先，OCR 兜底）；本脚本只输出素材。

输入: --pdf <路径> --out <json路径> --chunk-size N
输出(JSON):
  {
    "images":    [{"page", "fig_no", "b64", "bbox": [x0,y0,x1,y1]|null}, ...],
    "tables":    [{"page", "text"}, ...],
    "ocr_chunks":[{"content", "pages": [..]}, ...],   // OCR 文本分片（按 chunk-size）
    "error": "..." (失败时)
  }
"""
import argparse
import base64
import json
import os
import shutil
import tempfile
import traceback


def _chunk_with_pages(texts, chunk_size):
    """把 (page, text) 元素按 chunk_size 累积成分片，记录每分片的页码集合"""
    chunks = []
    cur = {"content": "", "pages": []}
    length = 0

    def flush():
        nonlocal cur, length
        if cur["content"].strip():
            chunks.append({"content": cur["content"].strip(), "pages": cur["pages"]})
        cur = {"content": "", "pages": []}
        length = 0

    for page, text in texts:
        text = text.strip()
        if not text:
            continue
        if cur["content"] and length + len(text) > chunk_size:
            flush()
        cur["content"] += ("\n" if cur["content"] else "") + text
        if page not in cur["pages"]:
            cur["pages"].append(page)
        length += len(text)
    flush()
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=2048)
    args = ap.parse_args()

    result = {"images": [], "tables": [], "ocr_chunks": []}
    img_dir = tempfile.mkdtemp(prefix="mildoc_hi_res_")
    try:
        from unstructured.partition.pdf import partition_pdf
        from unstructured.documents.elements import Image, Table, Text, Title, NarrativeText

        os.makedirs(img_dir, exist_ok=True)
        raw = partition_pdf(
            filename=args.pdf,
            extract_images_in_pdf=True,
            infer_table_structure=True,
            strategy="hi_res",
            languages=["chi_sim"],  # 中文 OCR
            extract_image_block_output_dir=img_dir,
        )

        # ---- 图片（视觉图区）----
        image_meta = []
        seen_key = set()
        page_img_counter = {}
        for el in raw:
            if not isinstance(el, Image):
                continue
            page = getattr(el.metadata, "page_number", None) or 1
            bbox = None
            coords = getattr(el.metadata, "coordinates", None)
            if coords is not None and hasattr(coords, "points") and len(coords.points) >= 2:
                try:
                    xs = [p[0] for p in coords.points]
                    ys = [p[1] for p in coords.points]
                    bbox = [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
                except (IndexError, ValueError, TypeError):
                    bbox = None
            raw_bytes = None
            key = None
            if hasattr(el.metadata, "image_base64") and el.metadata.image_base64:
                raw_bytes = base64.b64decode(el.metadata.image_base64)
                key = el.metadata.image_base64[:64]
            elif hasattr(el.metadata, "image_path") and el.metadata.image_path and os.path.exists(el.metadata.image_path):
                with open(el.metadata.image_path, "rb") as f:
                    raw_bytes = f.read()
                key = el.metadata.image_path
            if not raw_bytes:
                continue
            if key in seen_key:
                continue
            seen_key.add(key)
            fig_no = page_img_counter.get(page, 0)
            page_img_counter[page] = fig_no + 1
            image_meta.append({
                "page": page,
                "fig_no": fig_no,
                "b64": base64.b64encode(raw_bytes).decode(),
                "bbox": bbox,
            })

        # ---- 表格（结构化文本）+ OCR 文本 ----
        tables = []
        ocr_texts = []  # [(page, text)]
        for el in raw:
            page = getattr(el.metadata, "page_number", None) or 1
            if isinstance(el, Table):
                tables.append({"page": page, "text": str(el)})
            elif isinstance(el, (Text, Title, NarrativeText)):
                t = str(el).strip()
                if t:
                    ocr_texts.append((page, t))

        result["images"] = image_meta
        result["tables"] = tables
        result["ocr_chunks"] = _chunk_with_pages(ocr_texts, args.chunk_size)

    except Exception as e:
        result = {"error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}
    finally:
        shutil.rmtree(img_dir, ignore_errors=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
