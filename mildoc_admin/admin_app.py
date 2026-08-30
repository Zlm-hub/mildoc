# -*- coding: utf-8 -*-
"""MilDoc 管理后台（FastAPI 版本）。

单端口 8800 提供：统一登录/注册、文件浏览、客户管理、挂载记忆模块
（/api/chat 等）、托管聊天前端 /chat（mildoc_web/dist）。
鉴权从 Flask cookie session 改为 JWT：登录成功签发 token，前端存
localStorage 并在后续请求带 `Authorization: Bearer <token>`。
"""
from datetime import timezone
from io import BytesIO
from urllib.parse import unquote, quote

import pytz
from fastapi import FastAPI, Request, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from minio import Minio
from pymilvus import MilvusClient

import os
import sys
import json

# 将项目根加入 sys.path，以便导入独立模块 mildoc_memory / mildoc_admin.security
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dotenv import load_dotenv, find_dotenv

# 显式加载本模块 .env（绝对路径，避免从项目根目录启动 uvicorn 时找不到 mildoc_admin/.env）
# 注意：必须在 import mildoc_admin.security / mildoc_memory 之前，
# 否则 JWT_SECRET_KEY 等配置在 security 模块导入时读不到（fail-fast 会直接拒绝启动）。
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_ENV_PATH):
    load_dotenv(_ENV_PATH, override=False)

# 客户管理数据源（与 mildoc_memory 共用 MySQL mildoc_auth 库）
try:
    from mildoc_admin import db_auth as customer_db
except Exception as _e:  # noqa: BLE001
    customer_db = None
    print(f"[warn] 客户管理模块未加载（请确认已 uv sync 安装 pymysql 且 MySQL 已启动）：{_e}")

# 聊天记忆独立模块（会话/消息持久化 + RAG）+ 共享 JWT 安全
try:
    from mildoc_memory import memory_router, CHAT_DIST, ADMIN_OWNER_ID, memory_store
    from mildoc_admin.security import create_access_token, get_current_user, require_role
except RuntimeError:
    # 配置类错误（如 JWT_SECRET_KEY 缺失）必须暴露出来，禁止静默降级：
    # 带着坏配置启动 = 登录/鉴权全链路失效，比直接报错更危险。
    raise
except Exception as _e:  # noqa: BLE001
    memory_router = None
    CHAT_DIST = None
    ADMIN_OWNER_ID = -1
    memory_store = None
    create_access_token = None
    print(f"[warn] 聊天记忆模块/安全模块未加载：{_e}")


# ---------- 配置 ----------
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

MINIO_BUCKET = os.getenv("MINIO_BUCKET")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_REGION = os.getenv("MINIO_REGION")
MINIO_USE_VIRTUAL_HOST = os.getenv("MINIO_USE_VIRTUAL_HOST", "false").lower() == "true"
MINIO_USE_SSL = os.getenv("MINIO_USE_SSL", "false").lower() == "true"

MILVUS_HOST = os.getenv("MILVUS_HOST")
MILVUS_PORT = os.getenv("MILVUS_PORT")
MILVUS_USER = os.getenv("MILVUS_USER")
MILVUS_PASSWORD = os.getenv("MILVUS_PASSWORD")
MILVUS_DATABASE = os.getenv("MILVUS_DATABASE")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION")
MILVUS_INDEX_NAME = os.getenv("MILVUS_INDEX_NAME")
MILVUS_MM_COLLECTION = os.getenv("MILVUS_MM_COLLECTION", "mildoc_image_collection")


app = FastAPI(title="MilDoc Admin", version="1.1.0")

# 宽松 CORS：生产同源（8800 托管前端）不需要；开发期若用 Vue dev server 跨域调试用。
from starlette.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 模板（登录页/文件浏览等仍用 Jinja2）
_TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
templates = Jinja2Templates(directory=_TEMPLATES_DIR)


def _get_minio_client() -> Minio:
    client = Minio(
        endpoint=MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_USE_SSL,
        region=MINIO_REGION,
    )
    if MINIO_USE_VIRTUAL_HOST:
        client.enable_virtual_style_endpoint()
    return client


minio_client = _get_minio_client()

milvus_client = MilvusClient(
    uri=f"http://{MILVUS_HOST}:{MILVUS_PORT}",
    token=f"{MILVUS_USER}:{MILVUS_PASSWORD}",
    db_name=MILVUS_DATABASE,
)


# 挂载聊天记忆模块（客户会话持久化 + RAG + 聊天前端在 admin 侧用 StaticFiles 托管）
if memory_router is not None:
    app.include_router(memory_router)
    print("[info] 已挂载聊天记忆模块 mildoc_memory (memory_router)")

# 托管聊天前端 /chat（mildoc_web/dist）。JWT 存在 localStorage，导航不自动带 token，
# 因此页面本身不鉴权，由前端 JS 调 /api/auth/me 判断登录态后跳转。
if CHAT_DIST and os.path.isdir(CHAT_DIST):
    app.mount("/chat", StaticFiles(directory=CHAT_DIST, html=True), name="chat")
    print(f"[info] 已托管聊天前端 /chat -> {CHAT_DIST}")
else:
    print(f"[warn] 聊天前端目录不存在，未托管 /chat：{CHAT_DIST}")

# 托管静态资源（css/js）：/static
_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")
    print(f"[info] 已托管静态资源 /static -> {_STATIC_DIR}")
else:
    print(f"[warn] 静态资源目录不存在，未托管 /static：{_STATIC_DIR}")


def convert_utc_to_local(utc_datetime, timezone_name="Asia/Shanghai"):
    if not utc_datetime:
        return ""
    try:
        if utc_datetime.tzinfo is None:
            utc_time = utc_datetime.replace(tzinfo=timezone.utc)
        else:
            utc_time = utc_datetime
        local_tz = pytz.timezone(timezone_name)
        local_time = utc_time.astimezone(local_tz)
        return local_time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        app.logger.error(f"时区转换失败: {str(e)}")
        return utc_datetime.strftime("%Y-%m-%d %H:%M:%S") if utc_datetime else ""


# ============ 页面路由（不鉴权，由前端 JS 控制登录态） ============
@app.get("/")
async def index():
    return RedirectResponse(url="/login")


@app.get("/login")
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/files")
async def file_browser_page(request: Request, path: str = ""):
    return templates.TemplateResponse("file_browser.html", {"request": request, "current_path": path})


@app.get("/file/{file_path:path}")
async def file_detail_page(request: Request, file_path: str):
    return templates.TemplateResponse("file_detail.html", {"request": request, "file_path": file_path})


@app.get("/admin/customers")
async def admin_customers_page(request: Request):
    return templates.TemplateResponse("customer_management.html", {"request": request})


# ============ 客户认证（JWT 签发） ============
@app.post("/api/auth/register")
async def api_auth_register(request: Request):
    if customer_db is None:
        return JSONResponse({"success": False, "error": "客户管理模块未加载"}, status_code=500)
    data = await request.json()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    nickname = (data.get("nickname") or "").strip() or None
    email = (data.get("email") or "").strip() or None

    if not username or not password:
        return JSONResponse({"success": False, "error": "用户名和密码不能为空"}, status_code=400)
    if len(username) < 3 or len(username) > 64:
        return JSONResponse({"success": False, "error": "用户名长度需 3-64 字符"}, status_code=400)
    if len(password) < 6:
        return JSONResponse({"success": False, "error": "密码至少 6 位"}, status_code=400)
    if username.lower().startswith("admin"):
        return JSONResponse({"success": False, "error": "该用户名前缀保留，请更换"}, status_code=400)

    try:
        cid = customer_db.create_customer(username, password, nickname, email)
    except ValueError as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=409)
    except Exception as e:
        return JSONResponse({"success": False, "error": f"注册失败：{e}"}, status_code=500)

    token = create_access_token(username=username, role="customer", customer_id=cid)
    return JSONResponse({
        "success": True,
        "token": token,
        "role": "customer",
        "redirect": "/chat",
        "customer": {"id": cid, "username": username, "nickname": nickname, "email": email},
    })


@app.post("/api/auth/login")
async def api_auth_login(request: Request):
    data = await request.json()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if not username or not password:
        return JSONResponse({"success": False, "error": "用户名和密码不能为空"}, status_code=400)

    # 管理员：与 .env 比对
    if username.lower().startswith("admin"):
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            token = create_access_token(username=username, role="admin")
            return JSONResponse({"success": True, "token": token, "role": "admin", "redirect": "/files"})
        return JSONResponse({"success": False, "error": "管理员账号或密码错误"}, status_code=401)

    # 客户：MySQL 校验
    if customer_db is None:
        return JSONResponse({"success": False, "error": "客户管理模块未加载"}, status_code=500)
    row = customer_db.authenticate(username, password)
    if not row:
        return JSONResponse({"success": False, "error": "用户名或密码错误，或账号已被禁用"}, status_code=401)
    customer_db.update_last_login(row["id"])
    token = create_access_token(username=username, role="customer", customer_id=row["id"])
    conversations = memory_store.list_conversations(row["id"], limit=50) if memory_store else []
    return JSONResponse({
        "success": True,
        "token": token,
        "role": "customer",
        "redirect": "/chat",
        "customer": row,
        "conversations": conversations,
    })


@app.get("/api/auth/me")
async def api_auth_me(user: dict = Depends(get_current_user)):
    role = user.get("role")
    if role == "admin":
        conversations = memory_store.list_conversations(ADMIN_OWNER_ID, limit=50) if memory_store else []
        # 返回普通 dict：FastAPI jsonable_encoder 自动处理 datetime；
        # 用 JSONResponse 直出会因 datetime 不可序列化报 500（实测踩坑）
        return {
            "success": True,
            "role": "admin",
            "username": user.get("sub"),
            "customer": {"username": user.get("sub"), "nickname": "管理员", "role": "admin"},
            "conversations": conversations,
        }
    if role == "customer" and user.get("customer_id"):
        if customer_db is None:
            return JSONResponse({"success": False, "error": "客户管理模块未加载"}, status_code=500)
        row = customer_db.get_customer_by_id(user["customer_id"])
        conversations = memory_store.list_conversations(user["customer_id"], limit=50) if memory_store else []
        return {"success": True, "role": "customer", "customer": row, "conversations": conversations}
    return JSONResponse({"success": False, "error": "未登录"}, status_code=401)


@app.post("/api/auth/logout")
async def api_auth_logout():
    # JWT 无状态：后端无需作废，前端删除本地 token 即可
    return JSONResponse({"success": True, "message": "已登出"})


# ============ 客户管理（与 mildoc_web 共用 MySQL mildoc_auth 库） ============
@app.get("/api/admin/customers")
async def api_admin_customers(request: Request, user: dict = Depends(require_role("admin"))):
    if customer_db is None:
        return JSONResponse({"success": False, "error": "客户管理模块未加载"}, status_code=500)
    try:
        status_arg = request.query_params.get("status", None)
        status_filter = int(status_arg) if status_arg in ("0", "1") else None
        rows = customer_db.list_customers(limit=200, status=status_filter)
        total = customer_db.count_customers()
        active = customer_db.count_customers(status=1)
        # 返回普通 dict（jsonable_encoder 处理 datetime，JSONResponse 直出会 500）
        return {
            "success": True,
            "customers": rows,
            "total": total,
            "active": active,
        }
    except Exception as e:
        return JSONResponse({"success": False, "error": f"获取客户列表失败: {e}"}, status_code=500)


@app.post("/api/admin/customers/{customer_id}/status")
async def api_admin_customer_status(customer_id: int, request: Request, user: dict = Depends(require_role("admin"))):
    if customer_db is None:
        return JSONResponse({"success": False, "error": "客户管理模块未加载"}, status_code=500)
    try:
        data = await request.json()
        status_val = int(data.get("status", 1))
        if status_val not in (0, 1):
            return JSONResponse({"success": False, "error": "status 必须为 0 或 1"}, status_code=400)
        ok = customer_db.set_customer_status(customer_id, status_val)
        if not ok:
            return JSONResponse({"success": False, "error": "客户不存在"}, status_code=404)
        return JSONResponse({"success": True, "message": "状态已更新", "status": status_val})
    except Exception as e:
        return JSONResponse({"success": False, "error": f"更新失败: {e}"}, status_code=500)


# ============ 文件浏览 / 详情 / 下载 / 删除 / 目录 / 上传 ============
@app.get("/api/files")
async def api_files(path: str = "", user: dict = Depends(require_role("admin"))):
    try:
        if not minio_client.bucket_exists(MINIO_BUCKET):
            return JSONResponse({"error": f'桶 "{MINIO_BUCKET}" 不存在，请检查配置'}, status_code=500)

        search_prefix = path if path == "" else (path if path.endswith("/") else path + "/")
        objects = minio_client.list_objects(MINIO_BUCKET, prefix=search_prefix, recursive=False)

        files = []
        folders = set()
        for obj in objects:
            if obj.object_name == search_prefix.rstrip("/"):
                continue
            if search_prefix:
                if not obj.object_name.startswith(search_prefix):
                    continue
                relative_path = obj.object_name[len(search_prefix):]
            else:
                relative_path = obj.object_name
            if not relative_path:
                continue
            if "/" in relative_path:
                folder_name = relative_path.split("/")[0]
                if folder_name and folder_name not in folders:
                    folders.add(folder_name)
                    folder_path = path + "/" + folder_name if path else folder_name
                    files.append({
                        "name": folder_name,
                        "path": folder_path,
                        "type": "folder",
                        "size": 0,
                        "modified": "",
                    })
            else:
                files.append({
                    "name": relative_path,
                    "path": obj.object_name,
                    "type": "file",
                    "size": obj.size,
                    "modified": convert_utc_to_local(obj.last_modified),
                })
        return JSONResponse({"files": files})
    except Exception as e:
        if "SignatureDoesNotMatch" in str(e):
            return JSONResponse({"error": "MinIO 认证失败，请检查 ACCESS_KEY 和 SECRET_KEY 配置"}, status_code=500)
        elif "Connection" in str(e):
            return JSONResponse({"error": f"无法连接到 MinIO 服务器 ({os.getenv('ENDPOINT')})，请检查网络和地址配置"}, status_code=500)
        else:
            return JSONResponse({"error": f"获取文件列表失败: {str(e)}"}, status_code=500)


import base64, hashlib


def _get_doc_images(doc_path_name: str) -> list:
    """查询文档在图片集合中的记录，并尝试还原图片 base64 数据。

    返回 [{"image_path": str, "content": str, "page": int, "data_b64": str|None}, ...]
    - 对 PDF：从 MinIO 取原始文件，用 PyMuPDF 按 image_path 中的 page/img 定位重抽图片。
    - 对独立图片文件：直接从 MinIO 取原始文件转 base64。
    - 若图片集合无记录或提取失败，返回空列表（不影响文本分片展示）。
    """
    results = []
    try:
        milvus_client.load_collection(collection_name=MILVUS_MM_COLLECTION)
        rows = milvus_client.query(
            collection_name=MILVUS_MM_COLLECTION,
            filter=f'doc_path_name == "{doc_path_name}"',
            output_fields=["doc_name", "doc_path_name", "doc_type", "content", "image_path"],
            limit=50,
        )
    except Exception as e:
        print(f"查询图片集合失败: {e}")
        return results

    if not rows:
        return results

    # 判断是否 PDF（PDF 内嵌图需要从原文件重抽；独立图片直接取）
    # 注意：图片集合里存的是简写 "pdf"（不是完整 MIME "application/pdf"），两种都要匹配
    is_pdf = any(r.get("doc_type", "") in ("application/pdf", "pdf") for r in rows)
    # 统一用 _get_pdf_image_b64_map 重抽（与入库侧 parse_layout 的 image_path 格式一致）
    pdf_b64_map = _get_pdf_image_b64_map(doc_path_name) if is_pdf else {}

    for r in rows:
        ipath = r.get("image_path", "")
        entry = {
            "image_path": ipath,
            "content": r.get("content", ""),       # VLM 描述文本
            "data_b64": None,
        }
        if "#fig" in ipath:
            # hi_res 视觉图区：已落盘 MinIO mildoc_images/，直接取
            entry["data_b64"] = _get_minio_image_b64(ipath)
        elif is_pdf and "#" in ipath:
            # PyMuPDF 内嵌图 "doc.pdf#pageN#imgK" → 重抽 map 取
            entry["data_b64"] = pdf_b64_map.get(ipath)
        else:
            # 独立图片文件：直接从 MinIO 取
            try:
                resp = minio_client.get_object(MINIO_BUCKET, doc_path_name)
                raw = resp.read()
                resp.close()
                entry["data_b64"] = base64.b64encode(raw).decode()
            except Exception:
                pass

        # PDF：仅返回成功重抽到 base64 的行（旧字形数据/过滤掉的噪声不展示）
        # 独立图片：始终返回（即使取失败也展示占位）
        if is_pdf and not entry.get("data_b64"):
            continue

        results.append(entry)

    return results


def _get_pdf_image_b64_map(doc_path_name: str) -> dict:
    """从 MinIO 取 PDF 原文件，重抽所有图片（含字形过滤）返回 {image_path: base64}。

    与入库侧 pdf_parser.parse_layout 完全一致的提取方式：
    - `page.get_text("dict")` 图片块的 `image` 字段 = 解码后图片字节（无需 xref）
    - image_path = "{doc}#page{page}#img{img_no}"（img_no 为该页内图片块出现序号）
    用于文件详情页把图片渲染在所属文本分片内（图文混排）：文本分片已存 image_paths，
    这里按 image_path 定位重抽，避免把图片原文件存进 Milvus 撑大向量行。
    """
    out = {}
    try:
        resp = minio_client.get_object(MINIO_BUCKET, doc_path_name)
        pdf_data = resp.read()
        resp.close()
        import pymupdf as fitz
        from io import BytesIO as _BIO
        from PIL import Image as _PIL
        doc = fitz.open(stream=pdf_data, filetype="pdf")
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            try:
                d = page.get_text("dict")
            except Exception:
                continue
            img_counter = 0
            for b in d.get("blocks", []):
                if b.get("type") != 1:
                    continue
                raw = b.get("image")
                if not raw:
                    img_counter += 1
                    continue
                try:
                    im = _PIL.open(_BIO(raw))
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    if im.width < 30 or im.height < 30:
                        img_counter += 1
                        continue
                    if im.width * im.height < 5000:
                        img_counter += 1
                        continue
                    # 字形过滤：唯一颜色数 ≤ 16 视为黑底白字字形（与入库侧一致）
                    sample_step = max(1, (im.width * im.height) // 2000)
                    # list() 转换避免 PIL getdata 直接切片报错
                    sample_colors = set(list(im.getdata())[::sample_step])
                    if len(sample_colors) <= 16:
                        img_counter += 1
                        continue
                    buf = _BIO()
                    im.save(buf, "PNG")
                    png = buf.getvalue()
                except Exception:
                    img_counter += 1
                    continue
                ipath = f"{doc_path_name}#page{page_idx + 1}#img{img_counter}"
                out[ipath] = base64.b64encode(png).decode()
                img_counter += 1
        doc.close()
    except Exception as e:
        print(f"PDF 图片重抽失败: {e}")
    return out


def _get_minio_image_b64(ipath: str) -> str:
    """从 MinIO 取图片 base64：hi_res 落盘图（mildoc_images/{ipath}）或独立图片文件（ipath 即对象名）。

    优先查 hi_res 落盘前缀；找不到回退按对象名直取（独立图片文件）。
    """
    keys = [f"mildoc_images/{ipath}", ipath]
    for key in keys:
        try:
            r = minio_client.get_object(MINIO_BUCKET, key)
            raw = r.read()
            r.close()
            return base64.b64encode(raw).decode()
        except Exception:
            continue
    return None


@app.get("/api/file/{file_path:path}")
async def api_file_detail(file_path: str, user: dict = Depends(require_role("admin"))):
    try:
        decoded_path = unquote(file_path)
        if "%" in decoded_path:
            decoded_path = unquote(decoded_path)
        file_path = decoded_path

        try:
            file_stat = minio_client.stat_object(MINIO_BUCKET, file_path)
            file_info = {
                "doc_name": os.path.basename(file_path),
                "doc_path_name": file_path,
                "file_size": file_stat.size,
                "file_md5": file_stat.etag.strip('"'),
                "last_modified": convert_utc_to_local(file_stat.last_modified),
                "indexed": False,
                "index_time": "",
                "chunks": [],
            }
        except Exception as e:
            if "SignatureDoesNotMatch" in str(e):
                return JSONResponse({"error": "MinIO 认证失败，请检查 ACCESS_KEY 和 SECRET_KEY 配置"}, status_code=500)
            elif "NoSuchKey" in str(e) or "not found" in str(e).lower():
                return JSONResponse({"error": f"文件不存在: {file_path}"}, status_code=404)
            else:
                return JSONResponse({"error": f"获取文件信息失败: {str(e)}"}, status_code=500)

        try:
            milvus_client.load_collection(collection_name=MILVUS_COLLECTION)
            filter_expr = f'doc_path_name == "{file_path}"'
            results = milvus_client.query(
                collection_name=MILVUS_COLLECTION,
                filter=filter_expr,
                output_fields=["doc_name", "doc_path_name", "doc_type", "doc_md5", "doc_length", "content", "embedding_model", "image_paths"],
                limit=100,
            )
            if results:
                file_info["indexed"] = True
                first = results[0]
                file_info["doc_type"] = first.get("doc_type", "")
                file_info["indexed_md5"] = first.get("doc_md5", "")
                file_info["doc_length"] = first.get("doc_length", 0)
                file_info["embedding_model"] = first.get("embedding_model", "")
                # 布局感知：按 image_path 重抽图片 base64，随分片内联渲染
                is_pdf = file_info["doc_type"].lower() in ("application/pdf", "pdf")
                b64_map = _get_pdf_image_b64_map(file_path) if is_pdf else {}
                for result in results:
                    chunk_imgs = []
                    ipaths = result.get("image_paths") or []
                    if isinstance(ipaths, str):
                        try:
                            ipaths = json.loads(ipaths)
                        except (json.JSONDecodeError, ValueError):
                            ipaths = []
                    for ip in ipaths:
                        if "#fig" in ip:
                            # hi_res 视觉图区：已落盘 MinIO mildoc_images/，直接取
                            b64 = _get_minio_image_b64(ip)
                        elif is_pdf:
                            # PyMuPDF 内嵌图：按需重抽
                            b64 = b64_map.get(ip)
                        else:
                            # 独立图片文件：直接从 MinIO 取原文件
                            b64 = _get_minio_image_b64(ip)
                        if b64:
                            chunk_imgs.append({"data_b64": b64, "image_path": ip})
                    file_info["chunks"].append({
                        "content": result.get("content", ""),
                        "length": len(result.get("content", "")),
                        "images": chunk_imgs,
                    })
        except Exception as e:
            print(f"查询 Milvus 失败: {e}")

        # ---- 查询该文档的图片（图片集合）----
        file_info["images"] = _get_doc_images(file_path)

        return JSONResponse(file_info)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/image")
async def api_get_image(path: str, user: dict = Depends(get_current_user)):
    """按 image_path 返回图片 base64（chat 前端图文混排用，用 query 参数避免 # / 路由冲突）。

    - PDF 内嵌图 image_path 形如 "doc#pageN#img{xref}"：从 MinIO 取 PDF 原文件重抽。
    - 独立图片文件 image_path 即 MinIO 对象名：直接取原文件。

    任何登录用户（admin/customer）都可访问：admin 测试 chat 时也要用图；端点不返回敏感数据。
    """
    try:
        decoded = unquote(path)
        if "#fig" in decoded:
            # hi_res 视觉图区：已落盘 MinIO mildoc_images/，直接取
            b64 = _get_minio_image_b64(decoded)
        elif "#" in decoded:  # PyMuPDF 内嵌图（img 格式）→ 从 PDF 重抽
            try:
                b64_map = _get_pdf_image_b64_map(decoded.split("#")[0])
                b64 = b64_map.get(decoded)
            except Exception as e:
                return JSONResponse({"error": f"PDF 图片重抽失败: {e}"}, status_code=500)
        else:  # 独立图片文件
            try:
                resp = minio_client.get_object(MINIO_BUCKET, decoded)
                raw = resp.read()
                resp.close()
                b64 = base64.b64encode(raw).decode()
            except Exception as e:
                return JSONResponse({"error": f"图片读取失败: {e}"}, status_code=404)
        if not b64:
            return JSONResponse({"error": "图片不存在"}, status_code=404)
        return JSONResponse({"data_b64": b64, "image_path": decoded})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/file/{file_path:path}/download")
async def api_download_file(file_path: str, user: dict = Depends(require_role("admin"))):
    try:
        decoded_path = unquote(file_path)
        if "%" in decoded_path:
            decoded_path = unquote(decoded_path)
        file_path = decoded_path

        try:
            file_stat = minio_client.stat_object(MINIO_BUCKET, file_path)
        except Exception as e:
            if "NoSuchKey" in str(e) or "not found" in str(e).lower():
                return JSONResponse({"error": f"文件不存在: {file_path}"}, status_code=404)
            else:
                return JSONResponse({"error": f"获取文件信息失败: {str(e)}"}, status_code=500)

        try:
            response = minio_client.get_object(MINIO_BUCKET, file_path)
            file_data = response.read()
            filename = os.path.basename(file_path)
            content_type = file_stat.content_type or "application/octet-stream"
            encoded_filename = quote(filename, safe="")
            return Response(
                content=file_data,
                media_type=content_type,
                headers={
                    "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_filename}",
                    "Content-Length": str(len(file_data)),
                    "Cache-Control": "no-cache",
                },
            )
        except Exception as e:
            return JSONResponse({"error": f"下载文件失败: {str(e)}"}, status_code=500)
        finally:
            response.close()
            response.release_conn()
    except Exception as e:
        return JSONResponse({"error": f"下载请求处理失败: {str(e)}"}, status_code=500)


@app.delete("/api/file/{file_path:path}/delete")
async def api_delete_file(file_path: str, user: dict = Depends(require_role("admin"))):
    try:
        decoded_path = unquote(file_path)
        if "%" in decoded_path:
            decoded_path = unquote(decoded_path)
        file_path = decoded_path

        try:
            file_stat = minio_client.stat_object(MINIO_BUCKET, file_path)
            file_name = os.path.basename(file_path)
        except Exception as e:
            if "NoSuchKey" in str(e) or "not found" in str(e).lower():
                return JSONResponse({"error": f"文件不存在: {file_path}"}, status_code=404)
            else:
                return JSONResponse({"error": f"获取文件信息失败: {str(e)}"}, status_code=500)

        try:
            minio_client.remove_object(MINIO_BUCKET, file_path)
            try:
                milvus_client.load_collection(collection_name=MILVUS_COLLECTION)
                filter_expr = f'doc_path_name == "{file_path}"'
                results = milvus_client.query(
                    collection_name=MILVUS_COLLECTION,
                    filter=filter_expr,
                    output_fields=["id"],
                    limit=1000,
                )
                if results:
                    ids_to_delete = [str(result["id"]) for result in results]
                    milvus_client.delete(
                        collection_name=MILVUS_COLLECTION,
                        filter=f"id in {ids_to_delete}",
                    )
            except Exception as e:
                print(f"删除 Milvus 索引时出错 (文件已删除): {str(e)}")

            return JSONResponse({
                "success": True,
                "message": f'文件 "{file_name}" 删除成功',
                "file_name": file_name,
                "file_path": file_path,
            })
        except Exception as e:
            return JSONResponse({"error": f"删除文件失败: {str(e)}"}, status_code=500)
    except Exception as e:
        return JSONResponse({"error": f"删除请求处理失败: {str(e)}"}, status_code=500)


@app.post("/api/create-directory")
async def api_create_directory(request: Request, user: dict = Depends(require_role("admin"))):
    try:
        data = await request.json()
        if not data:
            return JSONResponse({"success": False, "error": "无效的请求数据"}, status_code=400)
        current_path = data.get("path", "")
        dir_name = (data.get("name") or "").strip()
        if not dir_name:
            return JSONResponse({"success": False, "error": "目录名称不能为空"}, status_code=400)
        import re
        if re.search(r'[/\\:*?"<>|]', dir_name):
            return JSONResponse({"success": False, "error": '目录名称不能包含以下字符: / \\ : * ? " < > |'}, status_code=400)
        if current_path:
            full_path = current_path.rstrip("/") + "/" + dir_name + "/"
        else:
            full_path = dir_name + "/"

        try:
            minio_client.stat_object(MINIO_BUCKET, full_path)
            return JSONResponse({"success": False, "error": "目录已存在"}, status_code=400)
        except Exception:
            pass

        minio_client.put_object(MINIO_BUCKET, full_path, BytesIO(b""), 0, content_type="application/x-directory")
        return JSONResponse({"success": True, "message": "目录创建成功"})
    except Exception as e:
        return JSONResponse({"success": False, "error": f"创建目录失败: {str(e)}"}, status_code=500)


@app.delete("/api/delete-directory")
async def api_delete_directory(request: Request, user: dict = Depends(require_role("admin"))):
    try:
        data = await request.json()
        if not data:
            return JSONResponse({"success": False, "error": "无效的请求数据"}, status_code=400)
        dir_path = (data.get("path") or "").strip()
        if not dir_path:
            return JSONResponse({"success": False, "error": "目录路径不能为空"}, status_code=400)
        if not dir_path.endswith("/"):
            dir_path += "/"

        try:
            minio_client.stat_object(MINIO_BUCKET, dir_path)
        except Exception:
            return JSONResponse({"success": False, "error": "目录不存在"}, status_code=404)

        objects = list(minio_client.list_objects(MINIO_BUCKET, prefix=dir_path, recursive=True))
        content_objects = [obj for obj in objects if obj.object_name != dir_path]
        if content_objects:
            return JSONResponse({"success": False, "error": "目录不为空，无法删除"}, status_code=400)

        minio_client.remove_object(MINIO_BUCKET, dir_path)
        return JSONResponse({"success": True, "message": "目录删除成功"})
    except Exception as e:
        return JSONResponse({"success": False, "error": f"删除目录失败: {str(e)}"}, status_code=500)


@app.post("/api/upload")
async def api_upload_files(
    request: Request,
    files: list[UploadFile] = File(...),
    path: str = Form(""),
    user: dict = Depends(require_role("admin")),
):
    try:
        upload_path = path
        if not files or all(f.filename == "" for f in files):
            return JSONResponse({"error": "没有选择有效的文件"}, status_code=400)

        uploaded_files = []
        failed_files = []

        for file in files:
            if file.filename == "":
                continue
            try:
                object_name = f"{upload_path}/{file.filename}" if upload_path else file.filename
                try:
                    minio_client.stat_object(MINIO_BUCKET, object_name)
                    failed_files.append({"filename": file.filename, "error": "文件已存在"})
                    continue
                except Exception:
                    pass

                content = await file.read()
                file_size = len(content)
                max_size = 500 * 1024 * 1024
                if file_size > max_size:
                    failed_files.append({"filename": file.filename, "error": f"文件过大 ({file_size / 1024 / 1024:.2f} MB > 500 MB)"})
                    continue

                minio_client.put_object(
                    MINIO_BUCKET,
                    object_name,
                    BytesIO(content),
                    file_size,
                    content_type=file.content_type or "application/octet-stream",
                )
                uploaded_files.append({"filename": file.filename, "object_name": object_name, "size": file_size})
            except Exception as e:
                failed_files.append({"filename": file.filename, "error": str(e)})

        result = {
            "success": len(uploaded_files) > 0,
            "uploaded_count": len(uploaded_files),
            "failed_count": len(failed_files),
            "uploaded_files": uploaded_files,
            "failed_files": failed_files,
            "message": f"成功上传 {len(uploaded_files)} 个文件",
        }
        if failed_files:
            result["message"] += f"，{len(failed_files)} 个文件上传失败"
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": f"文件上传处理失败: {str(e)}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "8800"))

    print("=" * 60)
    print("Mildoc 管理后台（FastAPI）启动中...")
    print(f"访问端口: {port}")
    print("=" * 60)

    uvicorn.run(app, host=host, port=port)
