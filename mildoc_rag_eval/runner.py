# -*- coding: utf-8 -*-
"""用现有 RAG 问答层（mildoc_web/rag_query.py）为数据集生成答案与检索上下文。

设计约束（不修改现有模块）：
- 只 import、不改动 rag_query.py。
- 通过「实例级方法包装」截获 RAGQuery._hybrid_retrieve 的完整检索结果，
  从而拿到 RAGAS 评估所需的完整上下文（query() 返回的 sources 只有 200 字预览）。
- rag_query 在 import 时会自行加载 mildoc_web/.env（override=True），
  因此 Milvus / LLM / Embedding / Rerank 配置自动就位，与问答侧完全一致。
"""
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

logger = logging.getLogger("mildoc_rag_eval.runner")

# 让 rag_query 的顶层 import `ssl_compat` 可解析（该模块在 mildoc_web 目录内）
_MILDOC_WEB_DIR = Path(__file__).resolve().parent.parent / "mildoc_web"
if str(_MILDOC_WEB_DIR) not in sys.path:
    sys.path.insert(0, str(_MILDOC_WEB_DIR))

from rag_query import RAGQuery  # noqa: E402  (延迟到 sys.path 处理后再导入)


class RagPredictor:
    """封装 RAG 问答调用，返回 answer + 完整 contexts。"""

    def __init__(self) -> None:
        self._service = RAGQuery()

    def predict(self, question: str) -> Dict[str, Any]:
        """单条预测：返回 {"answer", "contexts", "success", "error"}。

        contexts 为完整检索文本（重排+阈值过滤后真正喂给 LLM 的内容）；
        通过包装 _hybrid_retrieve 截获，避免二次检索。
        """
        captured: List[Dict[str, Any]] = []
        original = self._service._hybrid_retrieve

        def _wrapped(q: str):
            docs = original(q)
            captured.extend(docs)
            return docs

        self._service._hybrid_retrieve = _wrapped
        try:
            result = self._service.query(question)
        finally:
            self._service._hybrid_retrieve = original

        contexts = [d.get("content", "") for d in captured if d.get("content")]
        return {
            "answer": result.get("answer", ""),
            "contexts": contexts,
            "success": bool(result.get("success")),
            "error": result.get("error", ""),
        }

    def predict_many(self, questions: List[str],
                     limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """批量预测。limit 限制条数（用于快速试跑）。"""
        if limit and limit > 0:
            questions = questions[:limit]
        results = []
        for i, q in enumerate(questions, 1):
            logger.info("[%d/%d] %s", i, len(questions), q[:60])
            results.append(self.predict(q))
        return results
