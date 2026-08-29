# mildoc_memory · 问答 / 会话记忆层

## 职责
提供客户问答 API 与会话历史存储，**无独立进程**——由 `mildoc_admin` 通过 `include_router(memory_router)` 挂载，路由前缀即 `/api/chat` 等。

## 关键文件
- `memory_api.py` — `memory_router = APIRouter()`，定义所有 `/api/*` 接口
- `memory_store.py` — MySQL DAO（表 `customers` / `conversations` / `messages`，`customer_id` 冗余隔离）
- `memory_rag.py` — RAG 调用（默认直调 `mildoc_web/rag_query.py`；可配 `MEMORY_RAG_BASE_URL` 走远程 RAG 服务）
- `__init__.py` — 导出 `memory_router`、`chat_user_required`、`CHAT_DIST`、`ADMIN_OWNER_ID`

## 路由（经 admin 暴露）
- `POST /api/chat` — 客户提问，RAG 回答并落库会话
- `GET /api/conversations` — 当前客户会话列表
- `GET /api/conversations/{id}/messages` — 某会话消息
- `GET /api/memory/health`、`GET /api/health` — 健康检查
- 依赖 `chat_user_required`：解析 JWT，仅 `customer`/`admin` 可访问；按 `user["owner_id"]` 隔离会话

## 配置（`.env`）
`MYSQL_AUTH_*`（与 admin 共用 `mildoc_auth` 库）。可选 `MEMORY_RAG_BASE_URL`（默认空=本地直调）、`MEMORY_CHAT_DIST`（默认 `../mildoc_web/dist`）。
