# -*- coding: utf-8 -*-
"""unstructured hi_res PDF 解析器（MilDoc .venv 侧）。

对标 LlamaIndex `partition_pdf(strategy='hi_res')` 的图片提取：
- 通过 subprocess 调用 UNSTRUCTURED_PYTHON（如 E:\\Python3.11.4\\python.exe，LlamaIndex 环境）
  跑 scripts/unstructured_extract.py，用版面检测模型从页面渲染提取"视觉图区"
  （矢量/字形化配图，PyMuPDF XObject 提不到）。
- 文本不取 hi_res 的 OCR 结果（中文会乱码污染检索），复用 PyMuPDF parse_layout 的准确文本。
- 提取的渲染裁剪图**上传 MinIO `mildoc_images/` 落盘**（无法按需从 PDF 重抽），
  image_path 用 "{doc}#page{page}#fig{fig_no}" 与 PyMuPDF 的 "#img" 格式区分。
- 未配置 UNSTRUCTURED_PYTHON 或提取失败时返回 None，由调用方回退 parse_layout(PyMuPDF)。
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
from typing import Dict, Any, Optional

from .base import DocumentParser
from .pdf import PDFParser
from ..logger.logging import setup_logging

logger = setup_logging()

# hi_res 图片在 MinIO 的落盘目录前缀（对象名 = mildoc_images/{image_path}）
MINIO_IMAGE_PREFIX = "mildoc_images"


class UnstructuredParser(DocumentParser):
    """unstructured hi_res 图片提取（subprocess 复用 LlamaIndex 环境）"""

    def __init__(self, minio_client=None,
                 python_path: Optional[str] = None,
                 script_path: Optional[str] = None,
                 timeout: int = 900):
        self.minio_client = minio_client
        # 默认 python 解释器：环境变量优先，其次常见路径
        self.python_path = python_path or os.getenv("UNSTRUCTURED_PYTHON") or ""
        if not self.python_path and sys.platform == "win32":
            candidates = [
                r"E:\Python3.11.4\python.exe",  # 本机已验证可跑 hi_res
            ]
            for c in candidates:
                if os.path.exists(c):
                    self.python_path = c
                    break
        if not self.python_path or not os.path.exists(self.python_path):
            logger.warning("UnstructuredParser 未配置可用 UNSTRUCTURED_PYTHON（%s），将被跳过", self.python_path)
            self.python_path = None
        # 提取脚本路径
        self.script_path = script_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "scripts", "unstructured_extract.py")
        self.timeout = timeout
        self.minio_bucket = os.getenv("MINIO_BUCKET", "mildoc")

    # ------------------------------------------------------------------ #
    #  DocumentParser 接口
    # ------------------------------------------------------------------ #

    def supports(self, content_type: str) -> bool:
        """仅支持 PDF，且必须配置了可用的 UNSTRUCTURED_PYTHON"""
        if not self.python_path or not os.path.exists(self.script_path):
            return False
        return content_type.lower() in ['application/pdf', 'pdf']

    def parse(self, data: bytes) -> str:
        """纯文本解析（hi_res 文本 OCR 中文乱码，回退给 PyMuPDF）"""
        return PDFParser().parse(data)

    def parse_layout(self, data: bytes, chunk_size: int = 2048,
                     overlap_size: int = 128,
                     doc_path_name: str = "") -> tuple:
        """布局感知解析：PyMuPDF 准确文本分片 + hi_res 视觉图区（已上传 MinIO）。

        返回 (contents, images, chunk_image_idx) 与 PDFParser.parse_layout 同构：
          - images 每项 {"page","img_no","data","image_path","minio_key"}，
            image_path = "{doc}#page{page}#fig{img_no}"，minio_key 为已上传的 MinIO 对象名
          - 图片已上传 MinIO（mildoc_images/），调用方入库时直接用 image_path/minio_key
        失败返回 None（调用方回退 parse_layout(PyMuPDF)）。
        """
        if not (self.python_path and os.path.exists(self.script_path)):
            return None
        try:
            # 1) data 写临时 PDF 文件
            tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
            tmp_pdf.write(data)
            tmp_pdf.close()

            # 2) subprocess 调 3.11 环境跑 hi_res 图片提取
            tmp_out = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
            tmp_out.close()
            cmd = [
                self.python_path, self.script_path,
                "--pdf", tmp_pdf.name,
                "--out", tmp_out.name,
            ]
            logger.info("Unstructured hi_res 提取开始（subprocess %s）...", os.path.basename(self.python_path))
            proc = subprocess.run(cmd, capture_output=True, timeout=self.timeout)
            if proc.returncode != 0:
                logger.warning("hi_res 提取进程退出码 %d: %s", proc.returncode,
                               proc.stderr.decode("utf-8", "ignore")[-500:])
                return None
            with open(tmp_out.name, "r", encoding="utf-8") as f:
                result = json.load(f)
        except Exception as e:  # noqa: BLE001
            logger.warning("hi_res 提取失败（回退 PyMuPDF）: %s", e)
            return None
        finally:
            try:
                os.unlink(tmp_pdf.name)
            except Exception:
                pass
            try:
                os.unlink(tmp_out.name)
            except Exception:
                pass

        if "error" in result or not result.get("images"):
            if "error" in result:
                logger.warning("hi_res 提取返回错误: %s", str(result["error"])[:300])
            return None

        # 3) hi_res 图 → external_images（上传 MinIO）
        external_images = []
        for im in result["images"]:
            raw = base64.b64decode(im.get("b64") or "")
            if not raw:
                continue
            fig_no = im.get("fig_no", 0)
            page = im.get("page", 1)
            ipath = f"{doc_path_name}#page{page}#fig{fig_no}"
            minio_key = f"{MINIO_IMAGE_PREFIX}/{ipath}"
            try:
                if self.minio_client is not None:
                    import io as _io
                    self.minio_client.put_object(
                        self.minio_bucket, minio_key, _io.BytesIO(raw), len(raw),
                        content_type="image/jpeg" if raw[:3] == b"\xff\xd8\xff" else "image/png",
                    )
                external_images.append({
                    "page": page,
                    "img_no": fig_no,
                    "data": raw,
                    "bbox": im.get("bbox"),  # [x0,y0,x1,y1] 或 None
                    "image_path": ipath,
                    "minio_key": minio_key,
                })
            except Exception as e:  # noqa: BLE001
                logger.warning("hi_res 图上传 MinIO 失败（跳过该图）: %s", e)

        if not external_images:
            logger.warning("hi_res 无有效图片（全部上传失败或无图），回退 PyMuPDF")
            return None

        # 4) 文本分片：PyMuPDF 准确文本优先；扫描件（无原生文本）回退 OCR 中文
        #    （hi_res OCR 已配 chi_sim，不再乱码）
        layout = PDFParser().parse_layout(
            data, chunk_size=chunk_size, overlap_size=overlap_size,
            external_images=external_images,
        )
        if layout is None:
            return None
        contents, images, chunk_image_idx = layout

        # 4b) 判断是否扫描件（PyMuPDF 几乎提不到文本）→ 用 OCR 分片
        total_text = sum(len(c) for c in contents)
        ocr_chunks = result.get("ocr_chunks") or []
        if total_text < 100 and ocr_chunks:
            contents = [c.get("content", "") for c in ocr_chunks]
            # 图片按 page 重新挂到 OCR 分片（OCR 分片无 bbox，按页匹配）
            chunk_image_idx = [[] for _ in contents]
            for img_i, img in enumerate(images):
                page = img["page"]
                best_ci = None
                for ci, ch in enumerate(ocr_chunks):
                    if page in ch.get("pages", []):
                        best_ci = ci
                        break
                if best_ci is None:
                    # 邻近页
                    candidates = [ci for ci, ch in enumerate(ocr_chunks) if ch.get("pages")]
                    if candidates:
                        best_ci = min(candidates,
                                      key=lambda ci: min(abs(p - page) for p in ocr_chunks[ci]["pages"]))
                    else:
                        best_ci = 0
                chunk_image_idx[best_ci].append(img_i)
            logger.info("扫描件：PyMuPDF 文本过少(%d字)，改用 hi_res OCR 中文分片 %d 个",
                        total_text, len(contents))

        # 4c) 表格：每个表格作为独立文本分片追加（结构化内容可检索）
        tables = result.get("tables") or []
        for t in tables:
            ttext = (t.get("text") or "").strip()
            if ttext:
                contents.append(ttext)
                chunk_image_idx.append([])
        if tables:
            logger.info("表格识别: %d 个（已作为分片追加）", len(tables))

        contents, images, chunk_image_idx = self._finalize(
            contents, images, chunk_image_idx, external_images)

        logger.info("Unstructured hi_res 完成: %d 分片, %d 张图, %d 表格（%s）",
                    len(contents), len(images), len(tables),
                    "已上传 MinIO" if self.minio_client is not None else "未上传（minio_client 为空，仅验证模式）")
        return contents, images, chunk_image_idx

    def _finalize(self, contents, images, chunk_image_idx, external_images):
        """把 image_path/minio_key 挂回 images（调用方入库用）"""
        ext_by_page_no = {(e["page"], e["img_no"]): e for e in external_images}
        for img in images:
            e = ext_by_page_no.get((img["page"], img["img_no"]))
            img["image_path"] = e["image_path"] if e else ""
            img["minio_key"] = e["minio_key"] if e else ""
        return contents, images, chunk_image_idx
