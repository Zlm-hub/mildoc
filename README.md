# MilDoc 企业知识库与微信客服 RAG 系统

> 版本：1.1.0 ｜ 技术栈：Python 3.12 · Flask · LangChain · Milvus · MinIO/阿里云 OSS

MilDoc 是一套面向企业的「知识库管理 + 智能客服」系统。它把存放在对象存储（MinIO 或阿里云 OSS）中的文档自动解析、分块、向量化后写入 Milvus，并通过企业微信客服渠道，基于检索增强生成（RAG）自动回答客户问题，支持转人工、欢迎语与会话状态管理。

---

## 一、核心特性

- **多格式文档入库**：支持 PDF、Word、Excel、PowerPoint、Markdown、纯文本等格式（基于 `markitdown` + `PyPDF2` 解析）。
- **三种索引运行模式**：全量刷新（full-refresh）、排查补漏（backfill）、增量监听（listen）。
- **双对象存储后端**：MinIO（桶事件通知）与阿里云 OSS（MNS 消息队列）可切换。
- **RAG 智能问答**：向量召回 + Rerank 重排序 + LLM 生成，基于知识库内容作答，不编造。
- **多 Rerank 厂商**：内置阿里百炼（dashscope）与硅基流动（siliconflow）重排序适配。
- **企业微信客服集成**：回调验签/加解密、消息拉取、Cursor 去重、会话状态机、转人工。
- **可观测性**：可选接入 Langfuse，记录 LLM Token 消耗与调用链路。
- **管理后台**：Web 界面浏览、上传、下载、删除文档，并查看文档的索引分片状态。

---

## 二、系统架构

```
                         ┌─────────────────────────┐
   企业微信用户  ─────▶   │   企业微信客服平台        │
                         └───────────┬─────────────┘
                                     │ 回调 / 消息事件
                                     ▼
                         ┌─────────────────────────┐
                         │  mildoc_wxkf (端口 8890)  │  ← Flask 回调 + RAG 问答
                         │  · 消息加解密 / 验签       │
                         │  · 拉取消息 + Cursor 去重  │
                         │  · RAGService → LLM/重排   │
                         └───┬───────────────┬───────┘
                             │ 检索          │ 写入/查询
                             ▼               ▼
                    ┌─────────────┐    ┌──────────────────┐
                    │  Milvus     │    │  企业微信 API     │
                    │  向量库      │    │  (回复用户等)     │
                    └─────────────┘    └──────────────────┘

   运维/管理员 ──▶  ┌─────────────────────────┐
                    │  mildoc_admin (端口 8870) │  ← 管理后台 Web
                    └───────────┬─────────────┘
                                │ 浏览/上传/下载/删除
                                ▼
                    ┌─────────────────────────┐
                    │  MinIO / 阿里云 OSS       │  ← 对象存储
                    └───────────┬─────────────┘
                                │ 文件新增/删除事件
                                ▼
                    ┌─────────────────────────┐
                    │  mildoc_index (监听进程)  │  ← 文档解析 + 向量化
                    │  · 解析 → 分块 → Embedding │
                    │  · 写入 Milvus           │
                    └─────────────────────────┘

   可视化：mildoc_milvus（Attu，Docker，端口 8000→3000）
```

### 数据流：入库 → 问答

1. **入库链路**：文档存入 MinIO/OSS → `mildoc_index` 监听到事件 → 解析文本 → `RecursiveCharacterTextSplitter` 分块（默认 2048 字符，重叠 128）→ 调用 Embedding API 生成向量 → 写入 Milvus 集合。
2. **问答链路**：客户在企业微信发送消息 → `mildoc_wxkf` 收到回调 → 拉取消息并去重 → 向量召回候选片段 →（可选）Rerank 重排序 → 拼接知识库上下文送入 LLM → 生成回复并回传客户。

---

## 三、目录结构

```
mildoc_202601/
├── pyproject.toml              # 项目元信息/依赖（uv），readme 指向本文件
├── requirements-all.txt        # 全量依赖汇总
├── uv.lock                     # uv 锁定文件
│
├── mildoc_admin/               # 管理后台（Flask + gunicorn，端口 8870）
│   ├── admin_app.py            # Flask 应用：登录、文件浏览/上传/下载/删除、索引查看
│   ├── templates/              # 页面模板 login / file_browser / file_detail / base
│   ├── requirements.txt
│   ├── run_mildoc_admin        # 启动脚本
│   └── .env                    # 配置（不入库，见下方配置说明）
│
├── mildoc_index/               # 文档索引服务（解析 + 向量化）
│   ├── main.py                 # CLI 入口，三种运行模式
│   ├── embedding.py            # EmbeddingTool（OpenAI 兼容 Embedding 封装）
│   ├── milvus_api.py           # MilvusAPI（集合/索引创建、增删查、检索）
│   ├── minio_event_handler.py  # MinIO 桶事件监听与处理
│   ├── oss_event_handler.py    # 阿里云 OSS/MNS 事件监听与处理
│   ├── parser/                 # 文档解析器集合
│   │   ├── simple_object_parser.py  # 入口：按类型分发 + 分块
│   │   ├── pdf_parser.py / office_parser.py / markdown_parser.py
│   │   ├── text_parser.py / none_parser.py / document_parser.py
│   │   └── mineru_parser.py         # MinerU 高级解析（当前未启用）
│   ├── logger/                 # 日志模块（setup_logging）
│   ├── requirements.txt
│   ├── run_mildoc_index        # MinIO 模式启动脚本
│   ├── run_mildoc_index_oss    # OSS 模式启动脚本
│   └── .env
│
├── mildoc_wxkf/                # 企业微信客服 RAG 服务（Flask + gunicorn，端口 8890）
│   ├── wxkf_callback_app.py    # 回调入口：URL 验证 + 消息接收/解密
│   ├── kf_message_handler.py   # 客服消息处理：拉取/去重/回复/会话状态
│   ├── rag_service.py          # RAGService：检索 + 重排 + 生成
│   ├── rerank_service.py       # RerankService：多厂商重排序
│   ├── wecom_api.py            # 企业微信 API 封装
│   ├── cursor_manager.py       # Cursor / 消息去重（SQLite）
│   ├── config.py               # Config 配置类
│   ├── WXBizMsgCrypt.py        # 企业微信消息加解密
│   ├── requirements.txt
│   ├── run_mildoc_wxkf         # 启动脚本
│   └── .env
│
└── mildoc_milvus/              # Milvus 可视化
    └── run_attu                # 启动 Attu（Docker）
```

> 说明：`logger` 与 `parser` 两个内部包位于 `mildoc_index/` 下，被 `mildoc_index` 与 `mildoc_wxkf` 共同引用，请确保运行 `mildoc_wxkf` 时这两个包在 `PYTHONPATH` 中（详见「部署注意事项」）。

---

## 四、技术栈

| 分类       | 选型 |
|------------|------|
| 语言/运行 | Python 3.12（要求 `==3.12.*`）、[uv](https://github.com/astral-sh/uv) 包管理 |
| Web 框架  | Flask 3.1、Flask-Login、gunicorn |
| 向量库    | Milvus 2.6（`pymilvus`）、索引 IVF_FLAT + COSINE（nlist=1024，nprobe=64） |
| 对象存储  | MinIO / 阿里云 OSS（`alibabacloud-oss-v2` + `aliyun-mns-sdk`） |
| RAG       | LangChain（`langchain-milvus`、`langchain-openai` 等） |
| 文档解析  | `markitdown`（Office 套件）、`PyPDF2`（PDF）、`langchain-text-splitters`（分块） |
| LLM/Rerank | OpenAI 兼容 Chat/ Embedding API；Rerank 支持 dashscope / siliconflow |
| 可观测    | Langfuse（可选） |
| 加解密    | `pycryptodome`（企业微信消息加解密） |

---

## 五、环境要求

- Python 3.12
- 已安装 [uv](https://github.com/astral-sh/uv)
- 可访问的 Milvus 2.6 实例
- 可访问的 MinIO（或阿里云 OSS + MNS）
- 可用的 Embedding API 与 LLM API（OpenAI 兼容协议）
- 企业微信客服账号（CORP_ID、Token、EncodingAESKey、Secret 等）
- Docker（仅用于 Attu 可视化，可选）

---

## 六、快速开始

> 各模块相互独立，建议为每个模块单独维护一份 `.env`（仓库中 `.env` 已被 `.gitignore` 忽略，请勿提交密钥）。

### 1. 准备依赖

每个模块目录下均提供 `requirements.txt`，项目根通过 `uv.lock` 锁定版本。推荐用 `uv`：

```bash
# 进入任一模块目录，例如索引服务
cd mildoc_index
uv sync
```

### 2. 配置环境变量

复制各模块 `.env`（仓库已附示例 `.env`），按「七、配置说明」填写。关键项：MinIO 连接信息、Milvus 连接信息、Embedding/LLM 的 API Key 与 Base URL、企业微信相关凭据。

### 3. 依次启动服务

```bash
# (1) 索引服务：监听 MinIO 桶，自动入库
cd mildoc_index
./run_mildoc_index            # MinIO 模式
# 或 ./run_mildoc_index_oss   # OSS 模式

# 首次或重建索引（非监听）：
uv run main.py --provider minio --mode full-refresh   # 全量刷新
uv run main.py --provider minio --mode backfill       # 排查补漏

# (2) 微信客服 RAG 服务
cd mildoc_wxkf
./run_mildoc_wxkf

# (3) 管理后台
cd mildoc_admin
./run_mildoc_admin

# (4)（可选）Milvus 可视化
cd mildoc_milvus
./run_attu
```

启动后各服务端口：

| 服务          | 端口 | 说明 |
|---------------|------|------|
| mildoc_admin  | 8870 | 管理后台 Web |
| mildoc_wxkf   | 8890 | 企业微信客服回调 / RAG |
| Attu          | 8000 | Milvus 可视化管理（容器 3000 映射） |

---

## 七、配置说明（环境变量）

> 以下均为变量名，实际值请填入各模块 `.env`。`⚠️` 标记为必填。

### 7.1 对象存储（MinIO）

| 变量 | 说明 |
|------|------|
| `MINIO_BUCKET` ⚠️ | 桶名 |
| `MINIO_ENDPOINT` ⚠️ | 访问地址，如 `play.min.io:9000` |
| `MINIO_ACCESS_KEY` ⚠️ | Access Key |
| `MINIO_SECRET_KEY` ⚠️ | Secret Key |
| `MINIO_REGION` | 区域 |
| `MINIO_USE_SSL` | 是否启用 HTTPS（`true`/`false`） |
| `MINIO_USE_VIRTUAL_HOST` | 是否使用虚拟主机风格地址 |

### 7.2 向量库（Milvus）

| 变量 | 说明 |
|------|------|
| `MILVUS_HOST` ⚠️ | 主机 |
| `MILVUS_PORT` ⚠️ | 端口（默认 19530） |
| `MILVUS_USER` / `MILVUS_PASSWORD` ⚠️ | 账号密码 |
| `MILVUS_DATABASE` ⚠️ | 数据库名 |
| `MILVUS_COLLECTION` ⚠️ | 集合名 |
| `MILVUS_INDEX_NAME` ⚠️ | 索引名 |
| `MILVUS_VECTOR_DIM` ⚠️ | 向量维度（与 Embedding 模型一致，如 1536） |
| `MILVUS_INDEX_TYPE` | 索引类型 |

### 7.3 Embedding（向量化）

> ⚠️ 注意：两个模块使用的变量名不同，部署时请分别配置。
> - `mildoc_index` 读取：`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`ENBEDDING_MODEL`
> - `mildoc_wxkf` 读取：`LLM_EMBEDDING_API_KEY`、`LLM_EMBEDDING_BASE_URL`、`LLM_EMBEDDING_MODEL_NAME`

| 变量（按所属模块） | 说明 |
|------|------|
| `OPENAI_API_KEY` / `LLM_EMBEDDING_API_KEY` ⚠️ | Embedding API Key |
| `OPENAI_BASE_URL` / `LLM_EMBEDDING_BASE_URL` ⚠️ | 兼容 OpenAI 的 Base URL |
| `ENBEDDING_MODEL` / `LLM_EMBEDDING_MODEL_NAME` ⚠️ | 模型名（如 `text-embedding-v4`） |

### 7.4 管理后台（mildoc_admin）

| 变量 | 说明 |
|------|------|
| `ADMIN_USERNAME` ⚠️ | 后台登录账号 |
| `ADMIN_PASSWORD` ⚠️ | 后台登录密码 |
| `FLASK_SECRET_KEY` ⚠️ | Session 签名密钥 |
| `FLASK_HOST` / `FLASK_PORT` | 监听地址 / 端口（默认 8870） |
| `FLASK_DEBUG` | 调试模式 |

### 7.5 微信客服（mildoc_wxkf）

| 变量 | 说明 |
|------|------|
| `CORP_ID` ⚠️ | 企业 ID |
| `TOKEN` ⚠️ | 回调 Token |
| `ENCODING_AES_KEY` ⚠️ | 消息加解密 Key |
| `APP_SECRET` ⚠️ | 应用 Secret（主动调用 API） |
| `AGENT_ID` | 应用 ID |
| `HOST` / `PORT` | 服务监听地址 / 端口（默认 8890） |
| `DEBUG` | 调试模式 |
| `DATABASE_PATH` | Cursor/去重 SQLite 路径（默认 `messages.db`） |

**LLM（生成回答）**

| 变量 | 说明 |
|------|------|
| `LLM_MODEL_NAME` ⚠️ | 模型名 |
| `LLM_API_KEY` ⚠️ | API Key |
| `LLM_BASE_URL` ⚠️ | 兼容 OpenAI 的 Base URL |

**Rerank（可选）**

| 变量 | 说明 |
|------|------|
| `RERANK_PROVIDER` | `dashscope` 或 `siliconflow`（留空则不启用重排） |
| `RERANK_API_KEY` | 重排 API Key |
| `RERANK_MODEL_NAME` | 模型名（百炼 `gte-rerank-v2` / 硅基 `BAAI/bge-reranker-v2-m3`） |
| `RERANK_ENDPOINT` | 自定义 API 端点 |

**Langfuse（可选）**

| 变量 | 说明 |
|------|------|
| `LANGFUSE_ENABLE` | `true` 开启链路追踪 |
| `LANGFUSE_SECRET_KEY` / `LANGFUSE_PUBLIC_KEY` | 密钥 |
| `LANGFUSE_BASE_URL` | 服务地址 |

### 7.6 OSS 模式额外配置

使用 `mildoc_index` 的 OSS 模式（`--provider oss`）时，还需配置阿里云 OSS / MNS 相关凭据（参考 `oss_event_handler.py`），并确保已安装 `alibabacloud-oss-v2` 与 `aliyun-mns-sdk`（已列入依赖）。

---

## 八、索引服务运行模式

`cd mildoc_index && uv run main.py --provider <minio|oss> --mode <模式>`

| 模式 | 命令 | 说明 |
|------|------|------|
| 全量刷新 | `--mode full-refresh` | 遍历桶内全部对象，重建索引（先删后写） |
| 排查补漏 | `--mode backfill` | 仅入库 Milvus 中缺失的文档 |
| 增量监听 | `--mode listen` | 监听对象新增/删除事件，实时增量更新（生产推荐） |

解析与分块参数：默认 `chunk_size=2048`、`overlap=128`（`parser/simple_object_parser.py`）。单个文件上限 512MB。

---

## 九、企业微信接入

1. 在企业微信管理后台配置客服回调 URL，指向 `mildoc_wxkf` 服务的 `/callback/command`（需公网可达，建议经反向代理 + HTTPS）。
2. 填写 `CORP_ID`、`TOKEN`、`ENCODING_AES_KEY` 与 `APP_SECRET`，保证回调验签与消息解密通过。
3. 服务收到 `kf_msg_or_event` 事件后，后台线程调用企业微信「获取接待记录」接口拉取消息，依据 Cursor 去重，对符合条件的客户文本消息触发 RAG 回复。
4. 支持能力：欢迎语（用户进入会话）、文本问答、转人工（`转人工` 关键词触发，会话转入接待池）、图片/语音/视频/文件/位置/链接等消息的友好应答、会话状态变更回复。

> 客户消息仅在发送后 10 分钟内被自动回复，超时仅标记已处理、不作答（避免异常重发）。

---

## 十、部署注意事项

- **共享内部包路径**：`mildoc_wxkf` 依赖 `mildoc_index/logger` 与 `mildoc_index/parser` 两个内部包，且 `mildoc_wxkf` 直接 `import config` 等。部署 `mildoc_wxkf` 前，请通过 `PYTHONPATH` 或软链接把这两个包暴露给其运行环境，否则会报 `ModuleNotFoundError`。
- **Embedding 变量名不一致**：见 7.3，两个模块的 Embedding 配置键不同，需分别配置且模型维度须与 `MILVUS_VECTOR_DIM` 一致。
- **Milvus 维度**：集合 schema 中向量字段维度由 `MILVUS_VECTOR_DIM` 决定，变更模型后需重建集合。
- **生产运行**：启动脚本使用 `nohup ... &` 后台运行并将日志写入对应 `.log`。生产环境建议改用 systemd / 容器编排管理进程与日志。
- **MinIO 监听**：`listen` 模式依赖 MinIO 桶事件通知（Bucket Notification），请先在 MinIO 侧为对应桶开启 `s3:ObjectCreated:*` 与 `s3:ObjectRemoved:*` 事件。
- **密钥安全**：`.env` 已在各模块 `.gitignore` 中忽略，请勿将含真实密钥的文件提交到仓库。

---

## 十一、常见问题

- **启动报 `ModuleNotFoundError: logger` / `parser`**：`mildoc_wxkf` 未找到 `mildoc_index` 下的内部包，按「部署注意事项」配置 `PYTHONPATH`。
- **Milvus 连接/集合不存在**：检查 `MILVUS_*` 配置；索引服务启动时会自动创建集合与 IVF_FLAT 索引。
- **Embedding 维度不匹配**：确认 `MILVUS_VECTOR_DIM` 与所选 Embedding 模型输出维度一致（如 `text-embedding-v4` 为 1536）。
- **回复不触发**：确认该客服账号处于智能助手接待状态，且消息在 10 分钟时效内；检查 `mildoc_wxkf` 日志中 RAG / LLM 调用是否成功。
- **Attu 无法连接 Milvus**：`run_attu` 容器内默认连接 `localhost:19530`，跨主机部署时需在 Attu 界面手动填写 Milvus 地址，或调整容器网络。

---

## 许可证

内部项目，许可证请咨询项目负责人。
