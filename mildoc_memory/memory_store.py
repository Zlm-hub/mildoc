# -*- coding: utf-8 -*-
"""
mildoc_memory —— 聊天记忆数据访问层（独立模块）

负责 MySQL `mildoc_auth` 库中会话（conversations）/ 消息（messages）的持久化与查询。
- 客户身份由调用方（宿主 Flask app 的 session）提供 customer_id
- 所有查询强制按 customer_id 过滤，保证用户间数据隔离
- 不依赖 Flask，可被任意宿主进程复用

依赖：pymysql；连接配置读取本模块 .env（MYSQL_AUTH_*）。
"""
import os
import json
import pymysql
from contextlib import contextmanager
from dotenv import load_dotenv

# 优先加载本模块 .env（若宿主已加载过同键变量，可用 override=True 保证一致）
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_path):
    load_dotenv(_env_path, override=True)

MYSQL_CFG = {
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
        host=MYSQL_CFG["host"],
        port=MYSQL_CFG["port"],
        user=MYSQL_CFG["user"],
        password=MYSQL_CFG["password"],
        database=MYSQL_CFG["database"],
        charset=MYSQL_CFG["charset"],
        autocommit=True,
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        yield conn
    finally:
        conn.close()


# ---------- 会话 ----------
def create_conversation(customer_id: int, title: str = None) -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO conversations (customer_id, title) VALUES (%s, %s)",
                (customer_id, title),
            )
            return cur.lastrowid


def list_conversations(customer_id: int, limit: int = 50):
    """返回该客户的会话列表（含首条消息预览），按更新时间倒序。"""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       (SELECT content FROM messages m
                         WHERE m.conversation_id = c.id
                         ORDER BY m.created_at ASC LIMIT 1) AS first_message
                FROM conversations c
                WHERE c.customer_id = %s
                ORDER BY c.updated_at DESC
                LIMIT %s
                """,
                (customer_id, limit),
            )
            return cur.fetchall()


def get_conversation(customer_id: int, conversation_id: int):
    """校验会话归属（隔离），不存在或不属于该客户返回 None。"""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM conversations WHERE id=%s AND customer_id=%s",
                (conversation_id, customer_id),
            )
            return cur.fetchone()


# ---------- 消息 ----------
def add_message(conversation_id: int, customer_id: int, role: str, content: str,
                 sources=None, image_map=None) -> int:
    """持久化一条消息并刷新会话更新时间。role: 'user' | 'assistant'

    image_map: dict[str, {image_path, content}]，用于答案正文内联 [图N] 占位符渲染。
    老消息为 None，加载历史时由前端从 sources 兜底构造。
    """
    sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
    image_map_json = json.dumps(image_map, ensure_ascii=False) if image_map else None
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO messages (conversation_id, customer_id, role, content, sources, image_map) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (conversation_id, customer_id, role, content, sources_json, image_map_json),
            )
            cur.execute(
                "UPDATE conversations SET updated_at=NOW() WHERE id=%s", (conversation_id,)
            )
            return cur.lastrowid


def list_messages(conversation_id: int, customer_id: int):
    """返回某会话全部消息（按时间正序），强制按 customer_id 隔离。

    返回字段：id, role, content, sources, image_map, created_at。
    image_map 是 JSON 字符串，调用方按需反序列化。
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, role, content, sources, image_map, created_at FROM messages "
                "WHERE conversation_id=%s AND customer_id=%s ORDER BY created_at ASC, id ASC",
                (conversation_id, customer_id),
            )
            rows = cur.fetchall()
            for r in rows:
                for field in ("sources", "image_map"):
                    if r.get(field):
                        try:
                            r[field] = json.loads(r[field])
                        except Exception:
                            pass
            return rows


def delete_conversation(conversation_id: int, customer_id: int) -> bool:
    """删除会话及其关联消息（级联），强制 customer_id 隔离。返回是否成功。"""
    with get_conn() as conn:
        with conn.cursor() as cur:
            # 先校验归属
            cur.execute(
                "SELECT id FROM conversations WHERE id=%s AND customer_id=%s",
                (conversation_id, customer_id),
            )
            if not cur.fetchone():
                return False
            cur.execute("DELETE FROM messages WHERE conversation_id=%s", (conversation_id,))
            cur.execute("DELETE FROM conversations WHERE id=%s", (conversation_id,))
            return True
