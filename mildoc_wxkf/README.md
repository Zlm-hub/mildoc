# mildoc_wxkf · 企业微信客服（可选模块）

## 职责
企业微信客服回调接入：接收企微消息回调、解密、调用同一套 RAG 回答并回传。可选，需公网回调地址。

## 两个 FastAPI 应用
- `wxkf_callback_app.py` — 企微回调主应用（端口 8801）
  - `GET/POST /callback/command` — 企微 URL 校验（GET 回 `echostr`）与消息接收（POST 解密 `WXBizMsgCrypt`）
  - `/health`、`/`
- `chat_app.py` — 内置 HTML 聊天页（无需前端构建）
  - `GET /`、`POST /api/chat`、`GET /api/health`
- 辅助：`kf_message_handler.py`、`wecom_api.py`、`WXBizMsgCrypt.py`

## 启动
```bash
cd F:\mildoc项目\mildoc_202601\mildoc_wxkf   # 企微模块按相对导入，从本目录启动
uv run uvicorn wxkf_callback_app:app --host 0.0.0.0 --port 8801
# 或双击 run_mildoc_wxkf.bat
```

## 配置（`.env`，可选）
`CORP_ID` / `AGENT_ID` / `APP_SECRET` / `TOKEN` / `ENCODING_AES_KEY`（企微后台获取）、`MILVUS_*`、`LLM_*` / `RERANK_*`。
> 残留 `Flask服务器配置` / `DATABASE_PATH`（SQLite）为历史遗留，FastAPI 已忽略；当前用 uvicorn 启动、问答走 RAG（不依赖本地 SQLite）。
