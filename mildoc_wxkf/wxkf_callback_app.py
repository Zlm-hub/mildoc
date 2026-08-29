"""
企业微信回调服务端（FastAPI 版本）

功能：接收企业微信的回调验证和消息推送。
加解密逻辑（WXBizMsgCrypt）与业务处理函数保持不变，仅把 Web 框架从
Flask 换成 FastAPI。

运行：
    uv run python -m mildoc_wxkf.wxkf_callback_app
或：uvicorn wxkf_callback_app:app  （cwd=mildoc_wxkf）
"""
import logging
import os
import threading
import xml.etree.ElementTree as ET
from urllib.parse import unquote

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response, JSONResponse, PlainTextResponse, HTMLResponse

from WXBizMsgCrypt import WXBizMsgCrypt
from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="MilDoc 企业微信回调")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"=== 收到HTTP请求 === method={request.method} path={request.url.path}")
    response = await call_next(request)
    logger.info(f"=== 响应 === status={response.status_code}")
    return response


def get_wecom_config():
    """获取企业微信配置，优先从环境变量获取"""
    corp_id = Config.CORP_ID
    token = Config.TOKEN
    encoding_aes_key = Config.ENCODING_AES_KEY
    if not token or not encoding_aes_key:
        logger.error("缺少 TOKEN / ENCODING_AES_KEY 配置，请检查 Config 或环境变量")
        return None, None, None
    return corp_id, token, encoding_aes_key


def get_wxcrypt():
    corp_id, token, encoding_aes_key = get_wecom_config()
    if not all([corp_id, token, encoding_aes_key]):
        logger.error("企业微信配置不完整")
        raise HTTPException(status_code=500, detail="企业微信配置不完整")
    return WXBizMsgCrypt(token, encoding_aes_key, corp_id)


@app.get("/callback/command")
async def wecom_callback_get(request: Request):
    """企业微信回调验证（GET）：解密 echostr 并返回明文"""
    wxcrypt = get_wxcrypt()
    msg_signature = request.query_params.get("msg_signature", "")
    timestamp = request.query_params.get("timestamp", "")
    nonce = request.query_params.get("nonce", "")
    echostr = request.query_params.get("echostr", "")
    if not echostr or not all([msg_signature, timestamp, nonce]):
        raise HTTPException(status_code=400, detail="缺少必要参数")

    try:
        echostr = unquote(echostr)
        result = wxcrypt.VerifyURL(msg_signature, timestamp, nonce, echostr)
        if isinstance(result, tuple):
            ret, reply_echostr = result
        else:
            ret = result
            reply_echostr = None
        if ret != 0:
            logger.error(f"URL验证失败，错误码: {ret}")
            if ret == -40001:
                logger.error("签名验证失败 - 请检查 Token 配置是否与企业微信后台一致")
            elif ret == -40002:
                logger.error("AES 解密失败或 CorpID 不匹配 - 请检查 EncodingAESKey 和 CorpID 配置")
            raise HTTPException(status_code=403, detail=f"验证失败 {ret}")
        return PlainTextResponse(reply_echostr)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"URL验证过程发生错误: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/callback/command")
async def wecom_callback_post(request: Request):
    """企业微信回调推送（POST）：解密消息 → 处理 → 加密回包"""
    wxcrypt = get_wxcrypt()
    msg_signature = request.query_params.get("msg_signature", "")
    timestamp = request.query_params.get("timestamp", "")
    nonce = request.query_params.get("nonce", "")
    if not all([msg_signature, timestamp, nonce]):
        raise HTTPException(status_code=400, detail="缺少必要参数")

    try:
        post_data = (await request.body()).decode("utf-8")
        if not post_data:
            raise HTTPException(status_code=400, detail="POST 体为空")

        ret, msg = wxcrypt.DecryptMsg(post_data, msg_signature, timestamp, nonce)
        if ret != 0:
            raise HTTPException(status_code=403, detail=f"消息解密失败 {ret}")

        response_msg = handle_message(msg)
        if response_msg:
            ret, encrypted_msg = wxcrypt.EncryptMsg(response_msg, nonce, timestamp)
            if ret == 0:
                return Response(content=encrypted_msg, media_type="application/xml")
        return Response(content="", media_type="application/xml")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理 POST 请求时发生错误: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


def handle_message(msg):
    """处理解密后的消息（XML），返回要回复的 XML 或 None"""
    try:
        root = ET.fromstring(msg)
        msg_type = root.find("MsgType").text if root.find("MsgType") is not None else ""
        msg_id = root.find("MsgId").text if root.find("MsgId") is not None else ""
        logger.info(f"处理消息 - 类型: {msg_type}, 消息ID: {msg_id}")

        if msg_type == "event":
            event = root.find("Event").text if root.find("Event") is not None else ""
            logger.info(f"收到事件: {event}")
            return process_event_message(event, root)

        logger.info(f"收到其他类型消息，暂不处理: {msg_type}")
        return None
    except Exception as e:
        logger.error(f"处理消息时发生错误: {str(e)}")
        return None


def process_event_message(event, root):
    """处理事件消息（如微信客服消息事件）"""
    if event == "kf_msg_or_event":
        logger.info("收到微信客服事件，开始处理客服消息")
        token = root.find("Token").text if root.find("Token") is not None else ""
        open_kfid = root.find("OpenKfId").text if root.find("OpenKfId") is not None else ""
        if token and open_kfid:
            def process_kf_messages():
                try:
                    from kf_message_handler import KfMessageHandler
                    kf_handler = KfMessageHandler()
                    kf_handler.process_kf_event(token, open_kfid)
                except Exception as e:
                    logger.error(f"处理客服消息异常: {e}")

            thread = threading.Thread(target=process_kf_messages)
            thread.daemon = True
            thread.start()
            logger.info(f"已启动客服消息处理线程 - OpenKfId: {open_kfid}")
        else:
            logger.error("客服事件缺少必要参数 - Token 或 OpenKfId 为空")
        return None
    logger.info(f"收到其他事件类型: {event}")
    return None


@app.get("/health")
async def health_check():
    return JSONResponse({"status": "ok", "message": "企业微信回调服务运行正常"})


@app.get("/")
async def index():
    return HTMLResponse("<h1>企业微信回调服务</h1><p>服务正在运行...</p>")


if __name__ == "__main__":
    import uvicorn

    corp_id, token, encoding_aes_key = get_wecom_config()
    if not all([corp_id, token, encoding_aes_key]):
        logger.error("配置不完整，请检查企业微信相关配置（WECOM_CORP_ID / WECOM_TOKEN / WECOM_ENCODING_AES_KEY）")
        exit(1)

    logger.info("企业微信回调服务启动中...")
    logger.info(f"企业ID: {corp_id}")
    port = Config.PORT
    host = Config.HOST
    logger.info(f"启动服务 - 主机: {host} 端口: {port}")
    uvicorn.run(app, host=host, port=port)
