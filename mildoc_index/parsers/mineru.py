import os, sys

# 与同目录 pdf_parser.py 保持一致：相对导入
from .base import DocumentParser
from dotenv import load_dotenv

from ..logger.logging import setup_logging

load_dotenv()

logger = setup_logging()


class MinerUParser(DocumentParser):
    """MinerU 文档解析器，解析 PDF（含扫描件）与常见图片（JPG/PNG/WebP 等）。

    说明：
    - **服务器模式**：依赖一个已部署的 MinerU VLM 服务，地址写入环境变量
      ``MINERU_SERVER_URL``（如 http://127.0.0.1:8000）。本解析器只是该服务的
      HTTP 客户端，**不需要在本机安装 mineru / torch / 下载模型**，因此也适合
      在本地开发环境以"未启用"状态安全存在。
    - 未设置 ``MINERU_SERVER_URL`` 时，parse() 返回空字符串，不会抛异常。
    - 图片与 PDF 由 magic bytes 自动区分：PDF 直接解析，图片先由 MinerU 的
      ``images_bytes_to_pdf_bytes`` 转为单页 PDF 再走统一链路（与官方 CLI 一致）。
    """

    def __init__(self):
        self.server_url = os.getenv("MINERU_SERVER_URL")
        if not self.server_url:
            # 不抛异常：允许作为可选解析器被安全注册，
            # 真正调用 parse() 且缺地址时再降级返回空串。
            logger.warning("未设置 MINERU_SERVER_URL，MinerUParser 将无法调用 VLM 服务")
        else:
            logger.info(f"MinerU 服务器地址: {self.server_url}")

    def parse(self, data: bytes) -> str:
        """解析 PDF / 图片字节，返回 Markdown 文本。"""
        if not self.server_url:
            logger.error("MinerU 解析失败: MINERU_SERVER_URL 未设置")
            return ""

        # 延迟导入 mineru：本地未安装 mineru 时不会在模块加载阶段炸，
        # 只有服务器（已装 mineru + 配置了服务地址）真正调用时才导入。
        try:
            from mineru.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2
            from mineru.utils.pdf_image_tools import images_bytes_to_pdf_bytes
            from mineru.backend.vlm.vlm_analyze import doc_analyze as vlm_doc_analyze
            from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
            from mineru.utils.enum_class import MakeMode
        except ImportError as e:
            logger.error(f"MinerU 模块导入失败: {e}")
            logger.error("请确保 MinerU 服务已部署且本机已安装 mineru 依赖 (pip install mineru)")
            return ""

        try:
            # 按 magic bytes 区分 PDF 与图片：%PDF 开头为 PDF，否则按图片处理
            is_pdf = data[:4] == b"%PDF"

            if is_pdf:
                logger.info("正在使用 MinerU 解析 PDF 文档...")
                # 与官方 CLI 一致：先做一次 PDF 字节归一化（跳过损坏页）
                pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(data, 0, None)
            else:
                logger.info("正在使用 MinerU 解析图片文档...")
                # 图片 → 单页 PDF，走统一链路（同 mineru.cli.common.read_fn 的做法）
                pdf_bytes = images_bytes_to_pdf_bytes(data)

            # 使用 VLM 分析（http-client：把识别交给远程 MinerU 服务）
            logger.info("正在分析文档...")
            middle_json, _ = vlm_doc_analyze(
                pdf_bytes,
                backend="http-client",
                server_url=self.server_url,
                image_writer=None
            )

            # 获取 PDF 信息
            pdf_info = middle_json["pdf_info"]

            # 生成 Markdown 内容
            logger.info("正在生成 Markdown 内容...")
            md_content_str = vlm_union_make(pdf_info, MakeMode.MM_MD, None)

            logger.info(f"MinerU 解析完成，生成了 {len(md_content_str)} 字符的 Markdown 内容")
            return md_content_str.strip()

        except Exception as e:
            logger.error(f"MinerU 解析失败: {e}")
            return ""

    def supports(self, content_type: str) -> bool:
        """支持 PDF 与常见图片格式。"""
        ct = (content_type or "").lower()
        if ct in ['application/pdf', 'pdf']:
            return True
        return ct.startswith('image/')


if __name__ == "__main__":
    parser = MinerUParser()
    with open("../data/pdf3.pdf", "rb") as f:
        data = f.read()
    result = parser.parse(data)
    print("-" * 100)
    print(result)
