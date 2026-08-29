"""
SSL 兼容模块

必须在 openai / httpx 创建 SSLContext 之前加载。
用途：统一处理访问大模型网关时可能出现的 SSL 证书校验问题
（例如内网网关使用自签名证书、或经代理访问 OpenAI 兼容端点）。

当前为最小可用实现：仅确保 ssl 模块在依赖库之前被导入。
如需关闭证书校验（仅限本地/内网可信环境），可取消下方注释。
"""

import ssl  # noqa: F401  确保在 openai/httpx 之前完成 ssl 导入

# 仅当访问的是内网自签名证书网关时，才需要放开下面这行。
# 生产/公网环境请勿启用，以免降级为不校验证书。
# ssl._create_default_https_context = ssl._create_unverified_context
