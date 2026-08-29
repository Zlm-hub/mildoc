# mildoc_admin · 管理后台（FastAPI 主应用）

## 职责
唯一 Web 入口：登录页、文件管理、客户管理、托管 Vue 聊天前端（`/chat`），并挂载记忆层 API（`memory_router`）。JWT 鉴权在此签发。

## 启动
```bash
cd F:\mildoc项目\mildoc_202601            # 必须从项目根目录
uv run uvicorn mildoc_admin.admin_app:app --host 0.0.0.0 --port 8800
# 或双击 run_mildoc_admin.bat
```

## 关键文件
- `admin_app.py` — FastAPI 应用；页面路由 + `/api/*` 业务接口；挂载 `memory_router`/`/chat`/`/static`
- `security.py` — **JWT 共享模块**：`create_access_token` / `get_current_user` / `require_role`（admin 与 memory 共用）
- `db_auth.py` — 客户管理数据源（直连 MySQL `mildoc_auth`，与 memory 共用）
- `templates/` — Jinja 页面：`login.html` / `file_browser.html` / `file_detail.html` / `customer_management.html` / `base.html`
- `static/` — 管理端 JS/CSS（`main.js` 的 `MildocAuth` 负责登录态与自动带 `Authorization` 头）

## 路由
**页面**：`/`（→`/login`）、`/login`、`/files`、`/file/{path}`、`/admin/customers`
**认证**：`POST /api/auth/register`、`POST /api/auth/login`（返回 `token`）、`GET /api/auth/me`、`POST /api/auth/logout`
**管理（admin）**：`GET /api/admin/customers`、`POST /api/admin/customers/{id}/status`、`GET /api/files`、`GET /api/file/{path}`、`GET /api/file/{path}/download`、`DELETE /api/file/{path}/delete`、`POST /api/create-directory`、`DELETE /api/delete-directory`、`POST /api/upload`
**图片（图文混排）**：`GET /api/image?path=` — 按 image_path 返回图片 base64（`#fig` 格式从 MinIO `mildoc_images/` 取，`#img` 格式从 PDF 重抽，独立图片直接取原文件）
**记忆（来自 memory_router）**：`POST /api/chat`、`GET /api/conversations`、`GET /api/conversations/{id}/messages`、`GET /api/memory/health`、`GET /api/health`

## 鉴权
- 登录成功签发 JWT（HS256），`owner_id`：admin=`-1`、customer=`customer_id`。
- 密钥读 `JWT_SECRET_KEY`（`.env`，默认开发占位符，**生产务必修改**）；有效期 `JWT_EXPIRE_MINUTES`（默认 1440）。
- 受保护接口用 `Depends(require_role("admin"))` / `Depends(get_current_user)`；无/无效 token → 401。

## 配置（`.env`）
`MINIO_*`、`MILVUS_*`、`ADMIN_USERNAME`/`ADMIN_PASSWORD`、`MYSQL_AUTH_*`、`JWT_SECRET_KEY`（建议补）。
> 残留 `FLASK_*` 字样为历史遗留，FastAPI 已忽略。
