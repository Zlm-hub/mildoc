# -*- coding: utf-8 -*-
"""本地多模态 Embedding 服务（FastAPI，属于 mildoc_index.embedding）。

启动（.venv-vlm）：
    .venv-vlm\\Scripts\\python -m mildoc_index.embedding.mm_server --port 8100

接口：
    POST /embed_text    {"text": "..."}            -> {"vector": [2048]}
    POST /embed_image   multipart file=图片         -> {"vector": [2048]}
    GET  /health                                    -> {"status": "ok"}
    GET  /info                                     -> {"model","dim","device"}
"""
import argparse
import logging
import os
import sys

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mildoc_index.embedding import mm_embedder as embedder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("mildoc_index.mm_server")

app = FastAPI(title="MilDoc MM Embedding", version="0.1.0")


class EmbedTextRequest(BaseModel):
    text: str


@app.post("/embed_text")
def api_embed_text(req: EmbedTextRequest):
    try:
        return {"vector": embedder.embed_text(req.text)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        logger.error("embed_text 失败: %s", e)
        raise HTTPException(status_code=500, detail=f"embed 失败: {e}") from e


@app.post("/embed_image")
async def api_embed_image(file: UploadFile = File(...)):
    data = await file.read()
    try:
        return {"vector": embedder.embed_image(data)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        logger.error("embed_image 失败: %s", e)
        raise HTTPException(status_code=500, detail=f"embed 失败: {e}") from e


@app.get("/health")
def api_health():
    return {"status": "ok"}


@app.get("/info")
def api_info():
    return embedder.model_info()


def main():
    parser = argparse.ArgumentParser(description="MilDoc MM Embedding 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    import uvicorn
    logger.info("启动多模态 embedding 服务: http://%s:%d (预加载模型...)", args.host, args.port)
    embedder._ensure_loaded()  # noqa: SLF001  启动即加载，避免首个请求卡顿
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
