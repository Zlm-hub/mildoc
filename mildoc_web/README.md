# mildoc_web · Vue 前端 + RAG 查询

## 职责
- `src/`：Vue 3 客户聊天前端源码（登录、问答、会话历史、登出）。
- `rag_query.py`：RAG 查询实现（检索 Milvus + LLM 生成 + Rerank），**被 `mildoc_admin` 直接 import**，无独立服务。
- `dist/`：构建产物，由 admin 托管在 `/chat`。

> 旧 8910 独立 Web 服务已停用；本模块不再单独启动。

## 前端 JWT 适配
- `src/api/auth.js`：登录/注册后把 `token` 存 `localStorage`；`me()`、所有请求带 `Authorization: Bearer <token>`。
- `src/api/chat.js`：问答请求带 token；`fetchImage()` 按 image_path 调 `/api/image?path=` 取来源图片 base64。
- `App.vue` / `ChatHeader.vue`：用 token 判断登录态，失效自动跳登录页。
- `SourceCard.vue`：渲染来源卡片，含来源图片内联展示（图文混排）。

## 开发 / 构建
```bash
cd mildoc_web
npm install        # 仅首次
npm run dev        # 本地开发（Vite dev server）
npm run build      # 产出 dist/（admin 托管的是 dist/，改源码后必须 build）
```

## 配置（`.env`）
供 `rag_query.py` 使用：`MILVUS_*`、`LLM_MODEL_NAME`/`LLM_API_KEY`/`LLM_BASE_URL`、`LLM_EMBEDDING_*`、`RERANK_*`、`MYSQL_AUTH_*`、`WEB_RERANK_THRESHOLD`（默认 0.1）。
> `WEB_PORT` / `AUTH_JWT_*` 为旧 8910 体系遗留，已不用。Embedding 模型名/维度须与 `mildoc_index` 入库侧一致（当前 `qwen3.7-text-embedding` / dim 768）。
