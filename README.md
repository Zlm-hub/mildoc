# MilDoc 企业知识库 + 智能问答系统

> 版本 **1.2.0** · 更新 2026-08-28 · 后端框架 **FastAPI**

---

## 一、简介

MilDoc 是一个面向企业的 **知识库管理 + RAG 智能问答** 系统：

1. 管理员上传文档（PDF / Word / Excel / PPT / 文本 / 图片等）→ 存入 MinIO/OSS
2. 索引服务 `mildoc_index` 自动解析、切块、向量化，写入 Milvus
3. 客户登录后基于知识库提问，系统用 **RAG（检索 + 大模型）** 生成答案并附来源（含图片）
4. 每个客户的会话历史独立存储（MySQL），支持多轮记忆

## 二、当前进度

| 能力 | 状态 |
|---|---|
| 三个后端模块（admin / memory / wxkf）迁移 FastAPI | ✅ 已完成 |
| 鉴权：cookie session → **JWT（Bearer Token）** | ✅ 已完成 |
| 索引服务 `listen` 启动自动补存量 + 持续监听增量 | ✅ 已完成 |
| 客户注册 + 会话记忆层（MySQL `mildoc_auth`） | ✅ 已完成 |
| Vue 客户前端（`/chat`）由 admin 托管 | ✅ 已完成 |
| **图片图文混排**（图片出现在所属文字切片里，浏览页 + 聊天答案都内联） | ✅ 已完成 |
| **PDF 视觉图区提取**（hi_res 版面检测，矢量/字形化配图也能提取） | ✅ 已完成 |
| **OCR 中文**（扫描件兜底）+ **表格识别**（结构化入库） | ✅ 已完成 |
| **多模态图片检索**（本地 Qwen3-VL-Embedding，图片集合图搜图） | ✅ 已完成 |
| 模块整合（`mildoc_mm` 已并入 `mildoc_index`） | ✅ 已完成 |
| 企业微信客服（wxkf） | ⚠️ 可选模块，需公网回调地址 |

## 三、系统架构

```
                         ┌──────────────────────────────────────────────────┐
   浏览器（管理员/客户）──►│  mildoc_admin :8800   FastAPI，唯一 Web 入口        │
                         │   ├─ /login /files /file/... /admin/customers       │  Jinja 页面
                         │   ├─ /chat  → 托管 Vue SPA（mildoc_web/dist）         │
                         │   └─ /api/* → 含 memory_router（问答 / 会话历史）     │
                         └───────────────────┬────────────────────────────────┘
                                             │ import rag_query.py
                                             ▼
                                    RAG 检索（Milvus）+ LLM（DashScope）
                                             ▲
   MinIO/OSS ──文档──► mildoc_index（常驻）──解析/向量化──► Milvus
                          ├─ parsers/ 解析（PyMuPDF + hi_res + OCR + 表格）
                          ├─ embedding/ 向量化（文本 + 多模态 mm）
                          └─ store/ Milvus 读写
   mm 服务 :8100（可选，.venv-vlm）──► 图片多模态向量（图搜图）
   mildoc_wxkf :8801（可选，企微回调）──► 复用同一套 RAG 回答
   客户会话历史 ──► MySQL（mildoc_auth，memory_store）
```

> `mildoc_web`（8910 旧独立服务）已停用，现仅作为 Vue 前端源码 + `rag_query.py`，由 admin 直接 import，无独立进程。

## 四、技术栈

- **后端**：Python 3.12 · FastAPI 0.115 · uvicorn（开发）/ gunicorn `-k uvicorn.workers.UvicornWorker`（生产）
- **前端**：Vue 3 + Vite（`mildoc_web`，`npm run build` 产出 `dist/` 由 admin 托管）
- **向量库**：Milvus 2.6 standalone（Docker）
- **对象存储**：MinIO（本地）/ 阿里云 OSS（服务器）
- **RAG**：LangChain + DashScope（`qwen3.7-text-embedding` / `qwen3.8-max` / `gte-rerank-v2`）
- **PDF 解析**：PyMuPDF（文本+布局）+ unstructured hi_res（视觉图区/表格）+ Tesseract OCR（扫描件中文兜底）
- **多模态检索**：本地 Qwen3-VL-Embedding-2B（2048 维，图搜图，可选）
- **鉴权**：JWT（PyJWT，HS256）
- **记忆存储**：MySQL 5.7（`mildoc_auth` 库）
- **依赖管理**：uv（单根 `pyproject.toml` + 阿里云 PyPI 镜像）

## 五、模块一览

| 模块 | 职责 | 端口 | 启动方式 |
|---|---|---|---|
| `mildoc_index` | 文档入库引擎（解析/向量化/入库）+ 多模态 embedding 服务 | —（mm 服务 8100） | `uv run python -m mildoc_index.main --provider minio --mode listen` |
| `mildoc_admin` | 管理后台 + Web 入口 + 托管 `/chat` + 记忆 API | 8800 | `uv run uvicorn mildoc_admin.admin_app:app --port 8800` |
| `mildoc_memory` | 问答 / 会话 API（被 admin 挂载，**无独立进程**） | — | 由 admin 加载 |
| `mildoc_web` | Vue 前端源码 + `rag_query.py`（被 admin import，**无独立进程**） | — | `npm run build` 产出 dist |
| `mildoc_wxkf` | 企业微信客服回调（可选） | 8801 | `uv run uvicorn wxkf_callback_app:app --port 8801` |
| `mildoc_milvus` | Milvus 编排（`milvus_local` / `milvus_minio` / `milvus_oss`） | 19531 | `docker compose up -d` |
| `mildoc_rag_eval` | **RAG 评估（RAGAS，开发工具，独立 venv `.venv-eval`，不参与运行）** | — | `mildoc_rag_eval\run_eval.bat --dataset ...` |

> `mildoc_mm` 已并入 `mildoc_index`（多模态 embedding 现位于 `mildoc_index/embedding/`，服务启动命令 `python -m mildoc_index.embedding.mm_server`）。

## 六、快速开始（本机）

```bash
cd F:\mildoc项目\mildoc_202601

# 1) 中间件（MySQL + Milvus 栈），见部署指南 A1
# 2) （可选）多模态 embedding 服务（图片检索/图搜图，需 .venv-vlm）
mildoc_index\run_mm_server.bat
# 3) 索引服务（后台常驻）
uv run python -m mildoc_index.main --provider minio --mode listen
# 4) 管理后台（另一终端）
uv run uvicorn mildoc_admin.admin_app:app --host 0.0.0.0 --port 8800
# 浏览器打开 http://127.0.0.1:8800/login
```

完整部署 / 启动 / 排障见 [docs/部署与启动指南.md](docs/部署与启动指南.md)。

## 七、鉴权（JWT）

- 登录 `POST /api/auth/login` 返回 `token`；前端存 `localStorage`，后续请求带 `Authorization: Bearer <token>`。
- `owner_id`：管理员固定 `-1`；客户 = `customer_id`（用于会话隔离）。
- 密钥环境变量 **`JWT_SECRET_KEY`**（写在 `mildoc_admin/.env`，缺省为开发占位符 `mildoc-dev-secret-change-me`，**生产务必修改**）。
- 有效期 **`JWT_EXPIRE_MINUTES`**（默认 1440 = 24h）。
- 不再依赖浏览器 cookie；清 `localStorage` 即视为退出。

## 八、环境变量速查

各模块 `.env`（密钥不入库，`.gitignore` 已忽略）：

| 模块 .env | 关键项 |
|---|---|
| `mildoc_index/.env` | `MINIO_*`、`MILVUS_*`、`OPENAI_API_KEY`/`OPENAI_BASE_URL`、`ENBEDDING_MODEL`、`MINERU_SERVER_URL`（可选，服务器图片识别）、`LOCAL_VLM_URL`/`LOCAL_VLM_MODEL`（可选，本地 Ollama 图片描述） |
| `mildoc_admin/.env` | `MINIO_*`、`MILVUS_*`、`ADMIN_USERNAME`/`ADMIN_PASSWORD`、`MYSQL_AUTH_*`、`JWT_SECRET_KEY`（建议补） |
| `mildoc_memory/.env` | `MYSQL_AUTH_*`（与 admin 共用 `mildoc_auth` 库） |
| `mildoc_web/.env` | `MILVUS_*`、`LLM_*`、`LLM_EMBEDDING_*`、`RERANK_*`、`MYSQL_AUTH_*`（供 `rag_query` 用；`WEB_PORT`/`AUTH_JWT_*` 为旧 8910 体系遗留，已不用） |
| `mildoc_wxkf/.env`（可选） | `CORP_ID`/`AGENT_ID`/`APP_SECRET`/`TOKEN`/`ENCODING_AES_KEY`、`MILVUS_*`、`LLM_*`/`RERANK_*`（`Flask服务器配置`/`DATABASE_PATH` 为遗留，已不用） |

**可选的进阶配置**（有默认值，无需显式写）：

| 变量 | 默认值 | 用途 |
|---|---|---|
| `UNSTRUCTURED_PYTHON` | `E:\Python3.11.4\python.exe`（自动探测） | hi_res 视觉图区/OCR/表格提取的解释器 |
| `MM_EMBED_URL` | `http://127.0.0.1:8100` | 多模态 embedding 服务地址 |
| `MM_MODEL_REPO` | `Qwen/Qwen3-VL-Embedding-2B` | 多模态模型 |
| `MM_HF_HOME` | `D:/Local-model` | 模型缓存目录 |
| `MM_DEVICE` | `auto`（cuda/cpu） | 推理设备 |
| `MM_EMBED_DIM` | `2048` | 多模态向量维度 |

> ⚠️ `mildoc_admin/.env` 与 `mildoc_wxkf/.env` 里仍残留 `FLASK_*` 字样，FastAPI 已忽略，保留不影响运行（后续可清理）。

## 九、目录结构

```
mildoc_202601/
├─ pyproject.toml            # 单根依赖（uv）
├─ README.md                 # 本文
├─ docs/部署与启动指南.md     # 部署与启动（唯一运维文档）
├─ mildoc_index/             # 入库引擎（parsers/ + embedding/ + store/ + handler）
├─ mildoc_admin/             # 管理后台（FastAPI 主应用）
├─ mildoc_memory/            # 问答/会话 API（被 admin 挂载）
├─ mildoc_web/               # Vue 前端 + rag_query.py
├─ mildoc_wxkf/              # 企微客服（可选）
├─ mildoc_milvus/            # Milvus 编排
├─ mildoc_rag_eval/          # RAG 评估（RAGAS，独立 venv，开发工具）
└─ docker/mysql-auth/        # MySQL 中间件
```

## 十、文档导航

- [项目技术文档](docs/项目技术文档.md) — 系统架构、技术选型理由、数据模型、**难点复盘**、效果评估
- [部署与启动指南](docs/部署与启动指南.md) — 两种部署方式、端口、初始化、FAQ
- [RAG 评估报告](docs/RAG评估报告.md) — 16 条真实问答对的 RAGAS 评测结果与逐条明细
- [多模态检索设计方案](docs/多模态检索设计方案.md) — 方案 B 设计稿
- 模块 README：`mildoc_index` / `mildoc_admin` / `mildoc_memory` / `mildoc_web` / `mildoc_wxkf` / `mildoc_milvus` / `mildoc_rag_eval`
