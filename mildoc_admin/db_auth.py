# -*- coding: utf-8 -*-
"""
mildoc_admin 客户管理 + 认证（与 mildoc_memory 共用 MySQL mildoc_auth 库）

职责（仅客户账号层）：
- 注册 / 登录 / 资料查询（密码 PBKDF2 哈希）
- 客户列表 / 状态管理（管理员后台）

聊天记忆（会话/消息持久化）已独立到 mildoc_memory/memory_store.py，本模块不再包含。
admin 账号仍走 .env 硬编码，与本模块无关。
"""
import os
import hashlib
import secrets
import datetime
import pymysql
from contextlib import contextmanager
from dotenv import load_dotenv

# 显式加载本模块 .env（绝对路径，避免从项目根目录启动时找不到 mildoc_admin/.env）
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_ENV_PATH):
    load_dotenv(_ENV_PATH, override=False)

AUTH_CFG = {
    "host": os.getenv("MYSQL_AUTH_HOST", "127.0.0.1"),
    "port": int(os.getenv("MYSQL_AUTH_PORT", "3308")),
    "user": os.getenv("MYSQL_AUTH_USER", "root"),
    "password": os.getenv("MYSQL_AUTH_PASSWORD", "mildoc123"),
    "database": os.getenv("MYSQL_AUTH_DB", "mildoc_auth"),
    "charset": "utf8mb4",
}


@contextmanager
def get_conn():
    conn = pymysql.connect(
        host=AUTH_CFG["host"],
        port=AUTH_CFG["port"],
        user=AUTH_CFG["user"],
        password=AUTH_CFG["password"],
        database=AUTH_CFG["database"],
        charset=AUTH_CFG["charset"],
        autocommit=True,
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        yield conn
    finally:
        conn.close()


# ---------- 密码哈希 ----------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
    return salt.hex() + ":" + dk.hex()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(":")
        salt = bytes.fromhex(salt_hex)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
        return secrets.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


# ---------- 客户账号 DAO ----------
def create_customer(username: str, password: str, nickname: str = None, email: str = None) -> int:
    pw_hash = hash_password(password)
    with get_conn() as conn:
        with conn.cursor() as cur:
            try:
                cur.execute(
                    "INSERT INTO customers (username, password_hash, nickname, email) "
                    "VALUES (%s, %s, %s, %s)",
                    (username, pw_hash, nickname, email),
                )
                return cur.lastrowid
            except pymysql.err.IntegrityError as e:
                if e.args[0] == 1062:
                    raise ValueError("用户名或邮箱已存在")
                raise


def get_customer_by_username(username: str):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM customers WHERE username=%s", (username,))
            return cur.fetchone()


def get_customer_by_id(customer_id: int):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, username, nickname, email, status, created_at, last_login_at "
                "FROM customers WHERE id=%s",
                (customer_id,),
            )
            return cur.fetchone()


def authenticate(username: str, password: str):
    """校验客户账号密码，成功返回记录（不含密码哈希），失败返回 None。"""
    row = get_customer_by_username(username)
    if not row:
        return None
    if row.get("status", 1) != 1:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    row.pop("password_hash", None)
    return row


def update_last_login(customer_id: int):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE customers SET last_login_at=%s WHERE id=%s",
                (datetime.datetime.now(), customer_id),
            )


def list_customers(limit: int = 100, offset: int = 0, status: int = None):
    sql = (
        "SELECT id, username, nickname, email, status, created_at, last_login_at "
        "FROM customers"
    )
    args = []
    if status is not None:
        sql += " WHERE status=%s"
        args.append(status)
    sql += " ORDER BY id DESC LIMIT %s OFFSET %s"
    args.extend([limit, offset])
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall()


def count_customers(status: int = None) -> int:
    sql = "SELECT COUNT(*) AS c FROM customers"
    args = []
    if status is not None:
        sql += " WHERE status=%s"
        args.append(status)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchone()["c"]


def set_customer_status(customer_id: int, status: int) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE customers SET status=%s WHERE id=%s", (status, customer_id)
            )
            return cur.rowcount > 0
