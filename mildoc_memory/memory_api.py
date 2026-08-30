# -*- coding: utf-8 -*-
"""
mildoc_memory —— 聊天记忆 FastAPI 路由（独立模块）

挂载到宿主 FastAPI app（如 mildoc_admin 8800）后提供：
- POST /api/chat                 客户问答（自动持久化问答对到 MySQL）
- GET  /api/conversations        当前用户会话列表
- GET  /api/conversations/<id>/messages   某段会话历史（越权 404）
- GET  /api/memory/health        记忆模块健康检查
- GET  /api/health               聊天前端探活（兼容旧前端 chat.js）

鉴权：JWT（Bearer），依赖 mildoc_admin.security.get_current_user。
身份 owner_id：管理员固定 -1，客户 = customer_id（会话隔离）。
"""
import logging
import os
from fastapi import APIRouter, Request, Depends, HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import memory_store as store
from . import memory_rag as rag
from mildoc_admin.security import get_current_user

logger = logging.getLogger("mildoc_memory")

memory_router = APIRouter()

# 客户聊天前端静态目录（默认指向 mildoc_web/dist，可用 MEMORY_CHAT_DIST 覆盖）
CHAT_DIST = os.getenv(
    "MEMORY_CHAT_DIST",
    os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mildoc_web", "dist")
    ),
)

# 管理员在聊天记忆层的「保留 owner id」。
# 与客户 customer_id（自增正数）区分，保证管理员会话与所有客户会话彻底隔离。
ADMIN_OWNER_ID = -1

# 多轮上下文：注入给 RAG 的历史轮数（一轮 = 用户提问 + 客服回答）。
# 设为 0 即关闭多轮、退化为纯单轮问答。改环境变量后需重启生效。
MEMORY_HISTORY_TURNS = int(os.getenv("MEMORY_HISTORY_TURNS", "6"))


def _load_history(conversation_id: int, cid: int) -> list:
    """取最近 N 轮问答历史，供 RAG 做指代消解与上下文注入。

    必须在「本轮提问入库之前」调用，否则当前提问会被当成历史。
    读取失败不阻断问答，返回空列表退化为单轮。
    """
    if not conversation_id or MEMORY_HISTORY_TURNS <= 0:
        return []
    try:
        rows = store.list_messages(conversation_id, cid) or []
    except Exception as e:  # noqa: BLE001
        logger.warning("读取对话历史失败，退化为单轮问答: %s", e)
        return []
    tail = rows[-(MEMORY_HISTORY_TURNS * 2):]
    return [
        {"role": r["role"], "content": r["content"]}
        for r in tail
        if r.get("role") in ("user", "assistant") and r.get("content")
    ]


async def chat_user_required(user: dict = Depends(get_current_user)) -> dict:
    """聊天模块鉴权：允许客户与管理员访问。未登录/无效由 get_current_user 抛 401。"""
    if user.get("role") not in ("customer", "admin"):
        raise HTTPException(status_code=403, detail="无权访问聊天模块")
    return user


def _chat_pipeline(cid: int, question: str, conversation_id):
    """聊天的完整阻塞流水线：会话校验/创建 → 读历史 → 存用户问题 → RAG → 存回复。

    全程是同步阻塞 IO（MySQL + Milvus 检索 + 多次 LLM 调用），
    由调用方通过 run_in_threadpool 放进线程池执行，避免卡住主事件循环。
    返回 {"status": int, "body": dict}，status 供路由层设置 HTTP 状态码。
    """
    if conversation_id:
        if not store.get_conversation(cid, conversation_id):
            return {"status": 404,
                    "body": {"success": False, "answer": "", "error": "会话不存在或无权访问", "sources": []}}
    else:
        conversation_id = store.create_conversation(cid, title=question[:30])

    # 多轮上下文：必须先于本轮提问入库读取，否则当前提问会被算进历史
    history = _load_history(conversation_id, cid)

    store.add_message(conversation_id, cid, "user", question)

    result = rag.query_question(question, history)
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    # image_map 用于历史消息回放：切换对话时前端用此映射渲染 [图N] 占位符
    image_map = result.get("image_map") or None
    if result.get("success") and answer:
        store.add_message(conversation_id, cid, "assistant", answer, sources, image_map)

    result["conversation_id"] = conversation_id
    return {"status": 200, "body": result}


@memory_router.post("/api/chat")
async def api_chat(request: Request, user: dict = Depends(chat_user_required)):
    """客户问答入口。

    关键设计：路由本身是 async（只做非阻塞的请求体解析与会话 ID 校验），
    真正的重活（MySQL 读写 + Milvus 检索 + LLM 生成）通过 run_in_threadpool
    放进线程池执行——不占用主事件循环，多个客户可同时提问互不阻塞。
    """
    try:
        data = await request.json()
    except Exception:
        data = {}
    question = (data.get("message") or "").strip()
    conversation_id = data.get("conversation_id")
    cid = user["owner_id"]

    if not question:
        return JSONResponse({"success": False, "answer": "", "error": "请输入您的问题", "sources": []}, status_code=400)

    if conversation_id:
        try:
            conversation_id = int(conversation_id)
        except (TypeError, ValueError):
            return JSONResponse({"success": False, "answer": "", "error": "会话 ID 格式错误", "sources": []}, status_code=400)

    # 阻塞流水线进线程池
    outcome = await run_in_threadpool(_chat_pipeline, cid, question, conversation_id)
    return JSONResponse(outcome["body"], status_code=outcome["status"])


@memory_router.get("/api/conversations")
async def api_conversations(user: dict = Depends(chat_user_required)):
    rows = store.list_conversations(user["owner_id"], limit=50)
    # 普通 dict：jsonable_encoder 处理 datetime（JSONResponse 直出会 500）
    return {"success": True, "conversations": rows}


@memory_router.delete("/api/conversations/{conversation_id}")
async def api_delete_conversation(conversation_id: int, user: dict = Depends(chat_user_required)):
    ok = store.delete_conversation(conversation_id, user["owner_id"])
    if not ok:
        return JSONResponse({"success": False, "error": "会话不存在或无权访问"}, status_code=404)
    return {"success": True}


@memory_router.get("/api/conversations/{conversation_id}/messages")
async def api_conversation_messages(conversation_id: int, user: dict = Depends(chat_user_required)):
    cid = user["owner_id"]
    if not store.get_conversation(cid, conversation_id):
        return JSONResponse({"success": False, "error": "会话不存在或无权访问"}, status_code=404)
    messages = store.list_messages(conversation_id, cid)
    return {"success": True, "messages": messages}


@memory_router.get("/api/memory/health")
async def api_memory_health():
    """记忆模块健康检查（无需登录，供探活）"""
    try:
        with store.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS c FROM conversations")
                count = cur.fetchone()["c"]
        return JSONResponse({
            "status": "ok",
            "service": "mildoc-memory",
            "mysql_connected": True,
            "conversations_total": count,
        })
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"status": "error", "service": "mildoc-memory", "mysql_connected": False, "error": str(e)}, status_code=500)


@memory_router.get("/api/health")
async def api_health():
    """聊天前端探活（兼容 mildoc_web 旧前端 chat.js 的 /api/health 调用）。"""
    return JSONResponse({"status": "ok", "service": "mildoc-memory"})
