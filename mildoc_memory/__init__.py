# -*- coding: utf-8 -*-
"""
mildoc_memory —— MilDoc 聊天记忆独立模块

提供客户对话记忆的完整能力：
- memory_store.py  会话/消息 MySQL DAO（不依赖 Web 框架）
- memory_rag.py    RAG 问答编排（本地直调 mildoc_web 或 HTTP 远程）
- memory_api.py    FastAPI 路由（/api/chat、/api/conversations、/api/health）

使用方式（宿主 FastAPI app 挂载）：
    from mildoc_memory import memory_router, CHAT_DIST
    app.include_router(memory_router)
    app.mount("/chat", StaticFiles(directory=CHAT_DIST, html=True))

鉴权：JWT（Bearer），由 mildoc_admin.security.get_current_user 解析；
owner_id：管理员=-1，客户=customer_id（会话隔离）。
"""
from .memory_api import memory_router, chat_user_required, CHAT_DIST, ADMIN_OWNER_ID

__all__ = ["memory_router", "chat_user_required", "CHAT_DIST", "ADMIN_OWNER_ID"]
