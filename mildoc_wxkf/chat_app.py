"""
MilDoc 客户智能问答 Web 界面（FastAPI 版本）

替代企业微信客服回调：提供一个本地可访问的网页聊天界面，
直接复用 mildoc_wxkf 的 RAG 服务（rag_service.query_question）回答客户问题。

运行（Windows）：
    cd mildoc_wxkf
    uv run python -m mildoc_wxkf.chat_app
访问：http://127.0.0.1:8900
"""
import logging
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse

from rag_service import query_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MilDoc 本地问答")

_CHAT_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MilDoc 智能问答</title>
<style>
  body{font-family:-apple-system,Segoe UI,Roboto,'PingFang SC',sans-serif;margin:0;background:#f5f6f8;color:#222}
  .wrap{max-width:760px;margin:0 auto;padding:24px}
  h1{font-size:20px;color:#c0392b}
  #box{background:#fff;border-radius:12px;padding:16px;min-height:320px;box-shadow:0 2px 8px rgba(0,0,0,.06);margin-bottom:12px;overflow:auto}
  .msg{margin:10px 0;padding:10px 12px;border-radius:10px;max-width:85%}
  .user{background:#c0392b;color:#fff;margin-left:auto}
  .bot{background:#eef1f5}
  .src{font-size:12px;color:#888;margin-top:6px}
  .row{display:flex;gap:8px}
  input{flex:1;padding:10px;border:1px solid #ddd;border-radius:8px;font-size:14px}
  button{padding:10px 18px;border:0;border-radius:8px;background:#c0392b;color:#fff;cursor:pointer}
</style>
</head>
<body>
<div class="wrap">
  <h1>MilDoc 智能问答</h1>
  <div id="box"></div>
  <div class="row">
    <input id="q" placeholder="请输入您的问题..." onkeydown="if(event.key==='Enter')send()">
    <button onclick="send()">发送</button>
  </div>
</div>
<script>
const box=document.getElementById('box'), q=document.getElementById('q');
function add(cls,text){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;box.appendChild(d);box.scrollTop=box.scrollHeight;}
async function send(){
  const text=q.value.trim(); if(!text) return;
  q.value=''; add('user',text);
  const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text})});
  const j=await r.json();
  if(j.success){ add('bot',j.answer); if(j.sources&&j.sources.length) add('src','来源：'+j.sources.map(s=>s.doc_name).join('、')); }
  else add('bot', j.error||'未获取到回答');
}
</script>
</body>
</html>"""


def _answer(question: str) -> dict:
    """调用 RAG 服务，返回可序列化结果字典。"""
    try:
        resp = query_question(question)
    except Exception as e:  # 兜底：任何异常都转为友好结构
        logger.exception("RAG 查询异常")
        return {"success": False, "answer": "", "error": f"问答服务调用失败：{e}", "sources": []}

    sources = []
    for doc in (resp.source_documents or []):
        sources.append({
            "doc_name": getattr(doc, "doc_name", "未知文档"),
            "doc_path_name": getattr(doc, "doc_path_name", ""),
            "doc_type": getattr(doc, "doc_type", "unknown"),
            "content_preview": getattr(doc, "content_preview", ""),
            "similarity_score": getattr(doc, "similarity_score", None),
        })

    return {
        "success": bool(resp.success),
        "answer": resp.content or "",
        "error": resp.error_message or "",
        "sources": sources,
    }


@app.get("/")
async def index():
    return HTMLResponse(_CHAT_HTML)


@app.post("/api/chat")
async def api_chat(request: Request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    question = (data.get("message") or "").strip()
    if not question:
        return JSONResponse({"success": False, "answer": "", "error": "请输入您的问题", "sources": []}, status_code=400)
    return JSONResponse(_answer(question))


@app.get("/api/health")
async def api_health():
    return JSONResponse({"status": "ok", "service": "mildoc-chat"})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("CHAT_PORT", "8900"))
    uvicorn.run(app, host="0.0.0.0", port=port)
