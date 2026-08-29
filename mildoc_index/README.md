# mildoc_index · 文档入库引擎

## 职责

把对象存储（MinIO / 阿里云 OSS）里的文档解析、切块、向量化后写入 Milvus 向量库，供 RAG 检索。常驻运行。

同时内聚**多模态 embedding 服务**（原 `mildoc_mm`，已并入本模块），提供图片 2048 维向量，支撑图片集合的图搜图检索。

## 目录结构（按流水线顺序）

```
mildoc_index/
├── main.py            # 入口（full-refresh / backfill / listen 三模式）
├── logger/            # 日志（logs/mildoc_index.log）
├── parsers/           # ① 解析：文档/图片 → 文本 + 图片 + 表格
│   ├── base.py        #   DocumentParser 抽象基类
│   ├── object_parser.py  # SimpleObjectParser：解析器注册/分发 + 结果组装
│   ├── pdf.py         #   PDF 解析（PyMuPDF 布局感知，文本分片 + 图片关联）
│   ├── unstructured.py   # hi_res 视觉图区提取（subprocess 调 unstructured，矢量/字形配图）
│   ├── office.py      #   Office（markitdown）
│   ├── markdown.py    #   Markdown
│   ├── text.py        #   纯文本
│   ├── image.py       #   图片（本地 VLM 描述）
│   ├── mineru.py      #   MinerU 服务器模式（可选）
│   ├── none.py        #   兜底
│   ├── vlm_client.py  #   本地 VLM（Ollama qwen3-vl）描述客户端
│   └── scripts/unstructured_extract.py  # hi_res 提取脚本（UNSTRUCTURED_PYTHON 环境跑）
├── embedding/         # ② 向量化
│   ├── text.py        #   EmbeddingTool（DashScope 文本，dim 768）
│   ├── mm_client.py   #   MMEndpointClient（多模态 HTTP 客户端）
│   ├── mm_embedder.py #   Qwen3-VL-Embedding-2B 推理（仅 .venv-vlm）
│   ├── mm_server.py   #   多模态 embedding FastAPI 服务（仅 .venv-vlm）
│   └── mm_verify.py   #   模型验证脚本
├── store/             # ③ 存储
│   └── milvus.py      #   MilvusAPI（文本集合）+ MilvusImageAPI（图片集合）
├── minio_handler.py   # ④ MinIO 事件监听 + 入库编排
└── oss_handler.py     # ④ OSS 事件监听 + 入库编排（服务器）
```

## 入口与模式

入口 `main.py`（`main()`），用 argparse 接收参数：

```bash
# 必须 -m 模块方式（相对导入），不能 python main.py
uv run python -m mildoc_index.main --provider minio --mode listen
```

| `--mode` | 含义 |
|---|---|
| `listen` | 增量监听（MinIO `listenBucketNotification` 长轮询）。**启动时先自动 backfill 一次存量补漏，再进入监听**。日常使用 |
| `backfill` | 仅补桶中「尚未入库」的文档（幂等安全），手动补缺口 |
| `full-refresh` | 全量重建：删旧记录后重新解析桶内所有文档入库（知识库大改后用） |

`--provider`：`minio`（默认）/ `oss`。

## 处理流水线

```
文档上传 MinIO
   → 事件监听（minio_handler / oss_handler）
   → 解析（parsers/object_parser.py 分发）
       · PDF：hi_res 视觉图区（unstructured，若配 UNSTRUCTURED_PYTHON）→ PyMuPDF 文本分片 + 图片 bbox 关联
       · 扫描件：PyMuPDF 无文本时 → OCR（Tesseract chi_sim）中文分片兜底
       · 表格：infer_table_structure 结构化 → 独立分片入库
       · 图片：本地 VLM（qwen3-vl）描述文本
   → 向量化（embedding/text.py 文本 768 维；embedding/mm 图片 2048 维）
   → 入库（store/milvus.py）
       · 文本 chunk → 文本集合（含 image_paths 动态字段，图文混排）
       · 图片块 → 图片集合（dense_mm + chunk_seq 关联分片）
   → 供 admin 详情页 / chat 检索返回图文
```

## 关键能力

| 能力 | 实现 | 说明 |
|---|---|---|
| 布局感知图文混排 | `parsers/pdf.py`（PyMuPDF） | 图片按 bbox 关联到所属文字分片 |
| 矢量/字形配图提取 | `parsers/unstructured.py`（hi_res） | 版面检测从页面渲染裁剪视觉图区 |
| OCR 中文兜底 | unstructured hi_res + Tesseract `chi_sim` | 扫描件无原生文本时启用 |
| 表格识别 | unstructured `infer_table_structure` | 表格结构化文本入库可检索 |
| 图片描述 | `parsers/image.py` + `vlm_client.py` | 本地 Ollama qwen3-vl 生成中文描述 |
| 多模态图搜图 | `embedding/mm_*` + `store/milvus.py` 图片集合 | 文本/图片 → 2048 维向量 → 命中图片 |
| 自动建桶 | `minio_handler.py` | 启动时自动创建 MinIO 桶（无需手动） |

## 多模态 embedding 服务（可选）

图片检索（图搜图）需要本地 Qwen3-VL-Embedding-2B 服务，跑在**独立 venv `.venv-vlm`**（含 torch）：

```bash
# 双击 mildoc_index\run_mm_server.bat
# 或
.venv-vlm\Scripts\python -m mildoc_index.embedding.mm_server --port 8100
```

- 启动后访问 `http://127.0.0.1:8100/health` 验证。
- **必须在 index/admin 之前启动**（它们启动时探测 mm 服务）；mm 后启动需重启 index/admin。
- 服务不在时自动降级为纯文字问答，**不报错**。

## 配置（`.env`）

**必需**：`MINIO_*`、`MILVUS_*`、`OPENAI_API_KEY`/`OPENAI_BASE_URL`、`ENBEDDING_MODEL`。

**可选**（有默认值，无需显式写）：

| 变量 | 默认值 | 用途 |
|---|---|---|
| `UNSTRUCTURED_PYTHON` | `E:\Python3.11.4\python.exe`（自动探测） | hi_res/OCR/表格提取的解释器 |
| `MINERU_SERVER_URL` | 空（不启用） | 服务器 MinerU 图片识别 |
| `LOCAL_VLM_URL` | `http://127.0.0.1:11434/v1` | 本地 Ollama 图片描述 |
| `LOCAL_VLM_MODEL` | `qwen3-vl:4b` | 视觉模型 |
| `MM_EMBED_URL` | `http://127.0.0.1:8100` | 多模态服务地址 |
| `MM_EMBED_DIM` | `2048` | 多模态向量维度 |
| `MILVUS_MM_COLLECTION` | `mildoc_image_collection` | 图片集合名 |

### 本地图片理解（可选，无需 MinerU）

图片上传后，通过**本地 VLM（Ollama qwen3-vl）** 生成中文描述文本入库，使图片内容可被文本检索命中：

```bash
# 1) 拉取视觉模型（RTX 4060 8GB 可跑）
ollama pull qwen3-vl:4b
# 2) 在 .env 配置并重启 index
# LOCAL_VLM_URL=http://127.0.0.1:11434/v1
# LOCAL_VLM_MODEL=qwen3-vl:4b
```

- 未配置 / 模型未拉取 / 调用失败 → 图片跳过（**静默降级**）。
- 服务器模式若同时配了 `MINERU_SERVER_URL`，图片优先走 MinerU。

### hi_res 视觉图区提取（可选）

配置 `UNSTRUCTURED_PYTHON`（或依赖自动探测）后，PDF 的矢量/字形化配图（如 H3C「图 1-9」这类 PyMuPDF 提不到的）也能被提取：

- 依赖本机 Python 3.11 环境（`E:\Python3.11.4`，已装 unstructured + yolox + poppler + Tesseract）。
- 未配置/失败 → 自动回退 PyMuPDF（仅提光栅图）。
- 提取的视觉图区**上传 MinIO `mildoc_images/` 落盘**（image_path 用 `#fig` 格式区分）。

## 说明

- 自动创建 MinIO 桶（`mildoc`）与 Milvus 数据库（`mildoc`），无需手动。
- 模型名/维度须与 `mildoc_web/.env`（问答侧）一致，否则向量维度不对齐、检索失败。
