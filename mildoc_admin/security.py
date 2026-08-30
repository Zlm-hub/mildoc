# -*- coding: utf-8 -*-
"""JWT 鉴权（FastAPI 共享模块，admin 与 memory 共用）。

登录成功时由 admin 签发 JWT；前端把 token 存到 localStorage，
之后每个请求在 Authorization 头携带 `Bearer <token>`。
后端通过 `get_current_user` 依赖解析，返回 user dict：
    { "sub": 用户名, "role": "admin"|"customer",
      "customer_id": int|None, "owner_id": int }
owner_id：管理员固定 -1，客户 = customer_id（用于记忆层会话隔离）。
"""
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# ---------- 配置 ----------
# 安全要求：密钥必须由环境变量显式提供，绝不提供硬编码兜底值。
# 未配置时用默认值签发 token = 任何人可伪造管理员 token，因此启动期直接拒绝（fail-fast）。
SECRET_KEY = os.getenv("JWT_SECRET_KEY")
if not SECRET_KEY:
    raise RuntimeError(
        "JWT_SECRET_KEY 未配置：请在 mildoc_admin/.env 中设置随机密钥"
        "（如 `openssl rand -hex 24` 或 Python secrets.token_hex(24)）。"
        "禁止使用默认/空密钥，否则 token 可被伪造。"
    )
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))  # 默认 24h

# 从 `Authorization: Bearer <token>` 提取（auto_error=False 以便自定义 401 文案）
_bearer = HTTPBearer(auto_error=False)


def create_access_token(*, username: str, role: str, customer_id: Optional[int] = None) -> str:
    """签发 JWT。管理员 owner_id 固定 -1，客户 owner_id = customer_id。"""
    owner_id = -1 if role == "admin" else (customer_id or 0)
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "customer_id": customer_id,
        "owner_id": owner_id,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


async def get_current_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> dict:
    """解析 Bearer Token，返回 user dict；缺失/过期/无效一律 401。"""
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录或缺少 token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return decode_token(creds.credentials)
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="登录已过期，请重新登录")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效的 token")


def require_role(*roles: str):
    """生成依赖：当前用户 role 必须属于 roles，否则 403。"""

    async def _checker(user: dict = Depends(get_current_user)) -> dict:
        if user.get("role") not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该资源")
        return user

    return _checker
