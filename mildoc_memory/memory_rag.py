# -*- coding: utf-8 -*-
"""
mildoc_memory —— RAG 问答编排（独立模块）

封装知识库问答的调用，供记忆 API 使用：
- 默认直接复用 mildoc_web 的 rag_query（本地同仓库，避免额外部署服务）
- 若 MEMORY_RAG_BASE_URL 已配置，则改为走 HTTP 调用远程 RAG 服务（服务器部署解耦用）

query_question(question) -> dict {success, answer, error, sources}
"""
import os
import logging
import sys


logger = logging.getLogger("mildoc_memory")

RAG_BASE_URL = os.getenv("MEMORY_RAG_BASE_URL", "").rstrip("/")

_query_question = None
_init_error = None

if not RAG_BASE_URL:
    # 本地复用 mildoc_web 的 RAG 实现
    try:
        _web_dir = os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mildoc_web")
        )
        if _web_dir not in sys.path:
            sys.path.insert(0, _web_dir)
        from rag_query import query_question as _qq  # noqa: E402

        _query_question = _qq
        logger.info("记忆模块 RAG：复用 mildoc_web.rag_query（本地直调）")
    except Exception as e:  # noqa: BLE001
        _init_error = f"本地 RAG 加载失败：{e}"
        logger.error(_init_error)
else:
    logger.info("记忆模块 RAG：走 HTTP 远程服务 %s", RAG_BASE_URL)


def query_question(question: str, history: list = None) -> dict:
    """执行一次知识库问答。任何异常都返回错误 dict 而非抛异常。

    history: 多轮历史 [{"role": "user"|"assistant", "content": str}, ...]。
    本地模式下转发给 rag_query 做指代消解 + prompt 注入；为 None 时是纯单轮。
    """
    if RAG_BASE_URL:
        # HTTP 模式
        import requests

        try:
            payload = {"message": question}
            if history:
                payload["history"] = history
            resp = requests.post(
                f"{RAG_BASE_URL}/api/chat",
                json=payload,
                timeout=120,
            )
            if resp.status_code != 200:
                return {"success": False, "answer": "", "error": f"RAG 服务返回 {resp.status_code}", "sources": []}
            data = resp.json()
            return {
                "success": data.get("success", bool(data.get("answer"))),
                "answer": data.get("answer", ""),
                "error": data.get("error", ""),
                "sources": data.get("sources", []),
            }
        except Exception as e:  # noqa: BLE001
            return {"success": False, "answer": "", "error": f"RAG 远程调用失败：{e}", "sources": []}

    # 本地直调模式
    if _query_question is None:
        return {
            "success": False,
            "answer": "",
            "error": _init_error or "RAG 服务未初始化",
            "sources": [],
        }
    try:
        # 兼容：旧版 rag_query.query_question 无 history 形参，TypeError 时回退单轮
        try:
            result = _query_question(question, history=history)
        except TypeError:
            result = _query_question(question)
        if isinstance(result, dict):
            result.setdefault("success", False)
            result.setdefault("answer", "")
            result.setdefault("error", "")
            result.setdefault("sources", [])
            return result
        # 兼容旧 RAGResponse 对象
        return {
            "success": bool(getattr(result, "success", False)),
            "answer": getattr(result, "content", "") or "",
            "error": getattr(result, "error_message", "") or "",
            "sources": [],
        }
    except Exception as e:  # noqa: BLE001
        logger.exception("RAG 查询异常")
        return {"success": False, "answer": "", "error": f"问答服务调用失败：{e}", "sources": []}
