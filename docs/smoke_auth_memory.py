# -*- coding: utf-8 -*-
"""
MilDoc 冒烟测试（JWT 版，适配 FastAPI 迁移后）
启动前提：MySQL(3308) + Milvus(19531) + MinIO(19000) 已起，mildoc_index 可不在。
用法：
    cd F:\mildoc项目\mildoc_202601
    uv run python docs/smoke_auth_memory.py
通过判据：登录拿 token、带 token 访问受保护接口 200、无/伪造 token 401。
（不依赖 MinIO/Milvus/MySQL 也能跑通鉴权链路；仅客户问答会因无向量库失败，属预期。）
"""
import io
import os
import sys
import contextlib

# 避免加载客户管理/MySQL（冒烟只验鉴权 + 路由）
os.environ.setdefault("ADMIN_USERNAME", "admin")
os.environ.setdefault("ADMIN_PASSWORD", "admin123")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        import mildoc_memory
        mildoc_memory.memory_store = None
        import mildoc_admin.admin_app as app_mod
        app_mod.memory_store = None
    print("导入提示:", buf.getvalue().strip() or "(无)")

    from fastapi.testclient import TestClient
    c = TestClient(app_mod.app)

    results = []

    def check(name, ok):
        results.append((name, ok))
        print(("PASS " if ok else "FAIL ") + name)

    # 1. 页面与静态
    check("GET /login 渲染", c.get("/login").status_code == 200)
    check("GET /static/js/main.js 可访问", c.get("/static/js/main.js").status_code == 200)
    check("GET / -> 307 跳转 /login", c.get("/", follow_redirects=False).status_code in (302, 307))

    # 2. 未带 token 访问受保护接口 -> 401
    check("GET /api/files 无 token -> 401", c.get("/api/files").status_code == 401)
    check("GET /api/auth/me 无 token -> 401", c.get("/api/auth/me").status_code == 401)

    # 3. 管理员登录拿 token
    r = c.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    check("管理员登录 200", r.status_code == 200)
    tok = (r.json().get("token") or "") if r.status_code == 200 else ""
    check("登录返回 token", bool(tok))

    # 4. 带 token 访问受保护接口
    hdr = {"Authorization": f"Bearer {tok}"}
    check("GET /api/files 带 token -> 200", c.get("/api/files", headers=hdr).status_code == 200)
    me = c.get("/api/auth/me", headers=hdr)
    check("GET /api/auth/me 带 token -> 200 且 role=admin",
          me.status_code == 200 and me.json().get("role") == "admin")

    # 5. 伪造 token -> 401
    check("伪造 token -> 401", c.get("/api/files", headers={"Authorization": "Bearer abc.def.ghi"}).status_code == 401)

    # 6. 记忆层路由已挂载
    check("GET /api/health 200", c.get("/api/health").status_code == 200)
    check("POST /api/chat 无 token -> 401", c.post("/api/chat", json={"question": "x"}).status_code == 401)

    # 7. /chat 托管 SPA
    rc = c.get("/chat")
    check("GET /chat 托管 SPA", rc.status_code == 200)

    passed = sum(1 for _, ok in results if ok)
    print(f"\n结果: {passed}/{len(results)} 通过")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
