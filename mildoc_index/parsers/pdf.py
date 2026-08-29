from io import BytesIO
import hashlib
from PyPDF2 import PdfReader
from PIL import Image as PILImage

import sys, os

from .base import DocumentParser
from ..logger.logging import setup_logging

logger = setup_logging()

class PDFParser(DocumentParser):
    """PDF文档解析器"""

    def parse(self, data: bytes) -> str:
        """解析PDF文档"""
        try:
            reader = PdfReader(BytesIO(data))
            text_content = ""

            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text_content += page_text + "\n"

            return text_content.strip()

        except Exception as e:
            logger.error(f"PDF解析失败: {e}")
            return ""

    def extract_images(self, data: bytes, max_images: int = 20,
                       min_side: int = 120, min_area: int = 10000) -> list:
        """提取 PDF 内嵌图片（归一化为 PNG），供多模态向量化。

        - 用 PyMuPDF 抠出页面里的光栅图，CMYK/带 alpha 转 RGB，统一存为 PNG
          （Ollama qwen3-vl 等 VLM 只认 png/jpg，原始 jbig2/jpx 等直接喂会失败）。
        - 按图片内容 md5 去重（同一图在多页复用只留一份）。
        - **双重尺寸过滤**：min_side（短边 ≥ 像素）+ min_area（面积 ≥ px²），
          过滤掉字体字形/图标/分隔线等噪声（PDF 中单个汉字常被存为 50~100px 的图像 XObject，
          真正的配图/照片/截图通常面积 > 10000px²）。
        - 单文档上限 max_images 张，避免图文混杂 PDF 把图片集合撑爆。
        返回 [(page_num, png_bytes), ...]，page_num 从 1 开始。
        """
        try:
            import pymupdf as fitz  # PyMuPDF（fitz 旧名已弃用）
        except ImportError:
            logger.warning("未安装 PyMuPDF(pymupdf)，PDF 内嵌图提取跳过；请 pip install pymupdf")
            return []

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as e:
            logger.warning("PDF 打开失败，跳过图片提取: %s", e)
            return []

        results = []
        seen = set()
        count = 0
        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                for img in page.get_images(full=True):
                    xref = img[0]
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        if pix.n > 3:  # CMYK 或带 alpha → 转 RGB
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        if pix.width < min_side or pix.height < min_side:
                            continue
                        if pix.width * pix.height < min_area:
                            continue
                        png = pix.tobytes("png")
                    except Exception:
                        continue
                    h = hashlib.md5(png).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    results.append((page_idx + 1, png))
                    count += 1
                    if count >= max_images:
                        break
                if count >= max_images:
                    break
        finally:
            doc.close()
        return results

    def parse_layout(self, data: bytes, chunk_size: int = 2048,
                     overlap_size: int = 128, min_side: int = 30,
                     min_area: int = 5000,
                     external_images: list = None) -> tuple:
        """布局感知解析：文本分片 + 图片按空间位置关联到所属分片。

        对标 LlamaIndex `partition_pdf(hi_res)` + `get_context_around_image`：
        - `page.get_text("dict")` 返回按阅读顺序排列的文本块(type=0)与图片块(type=1)，
          每块带 bbox 坐标；图片块的 `image` 字段即解码后的图片字节（无需 xref）。
        - 文本块按 chunk_size 累积成分片（保留 langchain 风格的 overlap），同时记录
          每块合并后的 bbox 与页码范围。
        - 每张图片在同页找 Y 坐标最近的文本分片（文字在图上/下/重叠三种距离），把图片
          挂到该分片；整页大图则挂到邻近页分片。
        - 字形过滤（主防线）：PIL 采样 2000 像素统计唯一颜色数；≤ 16 视为黑底白字字形。
          这能精准区分"图 1-6 真实配图"与"汉字字形 XObject"（字形 ≈ 2~5 色；扫描图
          ≈ 几百~上千色）。尺寸门槛只做基本噪声过滤（min_side=30, min_area=5000），
          避免误杀窄长扫描条（h3c 这类图 633x19 是真实扫描内容）。

        external_images（可选）：unstructured hi_res 提取的视觉图区列表（矢量/字形化配图，
        XObject 提不到的），每项 {"page","img_no","data","bbox"}。传入时**跳过内部 XObject
        图片抽取**，直接用这些图（bbox 参与同页 Y proximity 关联）。data 为 PNG/JPG 原始字节。

        返回 (contents, images, chunk_image_idx)：
          - contents:        List[str]            文本分片列表
          - images:          List[dict]           去重+过滤后的图片，每项 {"page","img_no","data"}
          - chunk_image_idx: List[List[int]]      与 contents 等长，每项为该分片关联的 images 下标列表
        image_path 约定（调用方拼接）："{doc}#page{page}#img{img_no}"，img_no 为该页内图片块出现序号。
        失败（无 pymupdf / PDF 损坏）返回 None，由调用方回退到 parse()+extract_images()。
        """
        try:
            import pymupdf as fitz  # PyMuPDF
        except ImportError:
            logger.warning("未安装 pymupdf，parse_layout 不可用，回退纯文本")
            return None
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as e:
            logger.warning("PDF 打开失败，parse_layout 回退: %s", e)
            return None

        # 1) 收集每页的文本块 / 图片块（保持阅读顺序：PyMuPDF dict 块已按 y→x 排序）
        blocks = []  # {"kind","page","bbox","text"/"img_no","image"}
        for pi in range(len(doc)):
            page = doc[pi]
            try:
                d = page.get_text("dict")
            except Exception:
                continue
            img_counter = 0
            for b in d.get("blocks", []):
                if b.get("type") == 0:  # 文本块
                    txt = "\n".join(
                        span["text"]
                        for line in b.get("lines", [])
                        for span in line.get("spans", [])
                    ).strip()
                    if txt:
                        blocks.append({"kind": "text", "page": pi + 1,
                                        "bbox": tuple(b["bbox"]), "text": txt})
                elif b.get("type") == 1:  # 图片块（image 字段 = 解码后的图片字节）
                    blocks.append({"kind": "image", "page": pi + 1,
                                    "bbox": tuple(b["bbox"]),
                                    "img_no": img_counter, "image": b.get("image")})
                    img_counter += 1

        # 2) 文本块累积成分片，记录 bbox 与页码范围（带 overlap 前缀）
        chunks = []  # {"content","pages":set,"bbox":(x0,y0,x1,y1)}
        cur = {"content": "", "pages": set(),
               "x0": 1e9, "y0": 1e9, "x1": -1e9, "y1": -1e9}
        prefix = ""

        def flush():
            nonlocal cur, prefix
            text = (prefix + cur["content"]).strip()
            if text:
                chunks.append({
                    "content": text,
                    "pages": sorted(cur["pages"]),
                    "bbox": (cur["x0"], cur["y0"], cur["x1"], cur["y1"]),
                })
            prefix = cur["content"][-overlap_size:] if len(cur["content"]) > overlap_size else cur["content"]
            cur = {"content": "", "pages": set(),
                   "x0": 1e9, "y0": 1e9, "x1": -1e9, "y1": -1e9}

        for blk in blocks:
            if blk["kind"] != "text":
                continue
            if cur["content"] and len(cur["content"]) + len(blk["text"]) > chunk_size:
                flush()
            cur["content"] += ("\n" if cur["content"] else "") + blk["text"]
            cur["pages"].add(blk["page"])
            x0, y0, x1, y1 = blk["bbox"]
            cur["x0"] = min(cur["x0"], x0)
            cur["y0"] = min(cur["y0"], y0)
            cur["x1"] = max(cur["x1"], x1)
            cur["y1"] = max(cur["y1"], y1)
        flush()

        # 3) 图片块 → 抽取字节 + 配到同页 Y 最近的 chunk
        # 图片字节直接取 dict 块的 image 字段（解码后数据，无需 xref），
        # 经 PIL 归一化 PNG（CMYK/带alpha→RGB）并做字形过滤。
        # 字形检测：采样 2000 像素统计唯一颜色数；≤ 16 视为黑底白字字形。
        # 这是区分"图 1-6 真实配图"与"汉字字形 XObject"最可靠的特征
        # （字形 ≈ 2~5 色；扫描图 ≈ 几百~上千色）。
        # external_images 传入时跳过内部 XObject 抽取，改用 hi_res 视觉图区
        # （矢量/字形化配图，XObject 提不到），bbox 参与同页 Y proximity 关联。
        images = []
        seen = set()
        chunk_image_idx = [[] for _ in chunks]
        if external_images:
            img_candidates = [
                {
                    "page": e.get("page", 1),
                    "img_no": e.get("img_no", 0),
                    "data": e.get("data"),
                    "bbox": e.get("bbox") or (0, 0, 0, 0),
                }
                for e in external_images if e.get("data")
            ]
            # hi_res 图是渲染裁剪（jpg/png），直接 md5 去重
            img_candidates_dedup = []
            for e in img_candidates:
                h = hashlib.md5(e["data"]).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                img_candidates_dedup.append(e)
            img_candidates = img_candidates_dedup
        else:
            img_candidates = []
            for blk in blocks:
                if blk["kind"] != "image":
                    continue
                raw = blk.get("image")
                if not raw:
                    continue
                try:
                    im = PILImage.open(BytesIO(raw))
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    if im.width < min_side or im.height < min_side:
                        continue
                    if im.width * im.height < min_area:
                        continue
                    sample_step = max(1, (im.width * im.height) // 2000)
                    # list() 转换避免 PIL getdata 直接切片报错
                    sample_colors = set(list(im.getdata())[::sample_step])
                    if len(sample_colors) <= 16:
                        continue
                    buf = BytesIO()
                    im.save(buf, "PNG")
                    png = buf.getvalue()
                except Exception:
                    continue
                h = hashlib.md5(png).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                img_candidates.append({
                    "page": blk["page"], "img_no": blk["img_no"],
                    "data": png, "bbox": blk["bbox"],
                })

        for cand in img_candidates:
            images.append({
                "page": cand["page"],
                "img_no": cand["img_no"],
                "data": cand["data"],
            })
            img_i = len(images) - 1

            # 同页 Y 坐标最近的 chunk（LlamaIndex get_context_around_image 等价逻辑）
            page = cand["page"]
            img_top, img_bottom = cand["bbox"][1], cand["bbox"][3]
            best_ci, best_dist = None, float("inf")
            for ci, ch in enumerate(chunks):
                if page not in ch["pages"]:
                    continue
                cb = ch["bbox"]
                t_top, t_bottom = cb[1], cb[3]
                if img_top > t_bottom:        # 文字在图片上方
                    dist = img_top - t_bottom
                elif t_top > img_bottom:       # 文字在图片下方
                    dist = t_top - img_bottom
                else:                          # 文字与图片重叠
                    dist = 0
                if dist < best_dist:
                    best_dist, best_ci = dist, ci
            if best_ci is None:  # 该页无文本分片（整页大图）→ 邻近页分片
                for ci, ch in enumerate(chunks):
                    if ch["pages"] and abs(min(ch["pages"]) - page) <= 1:
                        best_ci = ci
                        break
                if best_ci is None:
                    best_ci = 0
            chunk_image_idx[best_ci].append(img_i)

        doc.close()
        contents = [c["content"] for c in chunks]
        return contents, images, chunk_image_idx

    def supports(self, content_type: str) -> bool:
        """检查是否支持PDF"""
        return content_type.lower() in ['application/pdf', 'pdf']


if __name__ == "__main__":
    parser = PDFParser()

    file_path = ["../data/pdf1.pdf", "../data/pdf2.pdf", "../data/pdf3.pdf", "../data/pdf4.pdf"]
    for path in file_path:
        with open(path, "rb") as f:
            data = f.read()
            result = parser.parse(data)
            print("\n\n")
            print(f"#################   文件路径: {path}    #################")
            print(result)

