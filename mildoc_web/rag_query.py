"""
MilDoc 客户前端 - RAG 问答层（mildoc_web 模块自包含实现）

设计原则（遵守"不修改现有模块"约束）：
- 不 import / 不改动 mildoc_wxkf、mildoc_index 任何代码。
- 使用本模块自带 `mildoc_web/.env` 配置 Milvus / LLM / Embedding / Rerank，
  因此与 mildoc_index 入库的向量维度（768 / qwen3.7-text-embedding）完全对齐。
- 修正了原 rag_service 在 pymilvus 2.6.5 下的连接 bug：使用 uri 而非旧的 host/port。

检索模式：统一混合检索（hybrid）
  MilvusClient.hybrid_search（dense HNSW + sparse BM25 双路召回）
    → 按 doc_path_name 父子归组 → rerank → 阈值 → LLM
  （需 Milvus ≥ 2.4，已确认 v2.6.7 支持；集合已由 mildoc_index 统一定义为混合 schema）

问答链路：
  问题向量化(dense) + 原文(sparse) -> hybrid_search 双路 top_k=20
    -> 按 doc_path_name 归组(取 top-N 父文档上下文)
    -> rerank top_n=5 -> 阈值过滤 -> LLM 生成 -> 返回答案+来源
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import defaultdict

import ssl_compat  # noqa: F401  复用项目的 SSL 兼容补丁（只读 import）
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mildoc_web.rag")

# ---- 加载本模块自带配置（自包含，不依赖 mildoc_wxkf） ----
_BASE = Path(__file__).resolve().parent
_SELF_ENV = _BASE / ".env"
if _SELF_ENV.exists():
    load_dotenv(_SELF_ENV, override=True)
else:
    logger.warning("未找到 mildoc_web/.env：%s", _SELF_ENV)


def _cfg(key: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(key, default)


# 与 rag_service.PROMPT_TEMPLATE 基本一致（严格知识库约束）
# 新增 {history_block}：多轮上下文注入槽位，无历史时渲染为空串。
PROMPT_TEMPLATE = """你是一位专业的客服人员，你的所有回答必须完全基于【知识库内容】。
{history_block}
知识库内容:
{context}

用户问题: {question}

【铁律 - 必须严格遵守】：
1. 【只用知识库】你的回答内容只能来自上面的【知识库内容】，禁止使用你自己的知识、经验、常识或记忆来补充、扩展或修改任何信息。即使你"知道"答案，只要知识库里没有，就绝不能写出来。
2. 【无信息就明说】如果知识库内容中找不到与用户问题相关的信息，或者信息不足以回答，直接回答："抱歉，知识库中暂无相关信息，建议您转接人工客服获取帮助。" 禁止编造、推测或给出知识库之外的内容。
3. 【照实引用】回答中的事实性内容（公司、产品、数据、事件、时间等）必须能在知识库内容中找到对应依据，不得自行添加。
4. 【回答格式】使用纯文本，不使用markdown；语言简洁明了，适合微信对话；语气礼貌专业；列举时用数字序号或简单分行。
5. 【转人工提示】遇到以下情况主动建议转接人工客服：复杂售后、需要个人账户信息查询、投诉纠纷、知识库无法覆盖的专业技术问题。
6. 【图片引用】若【知识库内容】末尾附有【可用图片】清单，当回答内容涉及到某张图片展示的内容时，就在对应位置单独一行输出 [图N]（N 为图片编号，例如 [图1]），不要使用其他格式，也不要把图片里的文字重复描述一遍；回答内容与图片无关时不要强行引用。
7. 【多轮上下文】若上方提供了【对话历史】，用它来理解用户问题中的指代（如"它""这个""上面那个"指的是历史中聊过的哪个对象）；但回答的事实内容仍必须来自【知识库内容】，历史只用于消歧，不能作为事实来源。

请基于以上铁律，为用户提供专业的客服回答："""


# 多轮检索用的「指代消解」提示：把带代词的追问改成独立完整的检索查询。
# 例：历史聊过"H3C S12500 交换机" + 新问"它的电源怎么接？" → "H3C S12500 交换机的电源怎么接？"
CONDENSE_PROMPT_TEMPLATE = """下面是用户与客服的历史对话，以及用户最新提的一个问题。

【对话历史】
{history}

【用户最新问题】
{question}

请把"用户最新问题"改写成一个**不依赖对话历史也能独立理解**的检索查询。要求：
1. 如果最新问题里有代词或省略（如"它""这个""上面那个""怎么装"），用历史里对应的具体对象名称替换掉。
2. 只输出改写后的那一条查询文本本身，不要任何解释、标点包裹或前缀。
3. 如果最新问题本身已经完整独立，原样输出即可。
4. 不要编造历史里没有出现过的对象。"""


# 多轮开关：关掉后 RAG 完全退化为单轮（history 不参与检索改写、也不注入 prompt）
_CONDENSE_QUERY = os.getenv("RAG_CONDENSE_QUERY", "1").lower() not in ("0", "false", "no")

# 历史单条消息最大注入字符数（防止超长答案把 context 挤爆）
_HISTORY_MSG_LIMIT = int(os.getenv("RAG_HISTORY_MSG_LIMIT", "500"))


def _format_history_block(history: Optional[List[Dict[str, str]]]) -> str:
    """把历史消息渲染成 prompt 段落；无历史时返回空串（template 里不留空行噪音）。"""
    if not history:
        return ""
    lines = []
    for m in history:
        role = "用户" if m.get("role") == "user" else "客服"
        content = (m.get("content") or "").strip()
        if not content:
            continue
        # 去掉历史里的 [图N] 占位符：历史轮次的图片编号与当前轮不通用，
        # 保留会让模型误以为可以引用旧编号。连带的空格/标点前空格一并清理。
        content = re.sub(r"\[图\d+\]\s*", "", content).strip()
        content = re.sub(r"\s+([，。；、！？：])", r"\1", content)
        content = re.sub(r"[ \t]{2,}", " ", content)
        if len(content) > _HISTORY_MSG_LIMIT:
            content = content[:_HISTORY_MSG_LIMIT] + "..."
        lines.append(f"{role}: {content}")
    if not lines:
        return ""
    return "\n【对话历史】（仅供理解指代，不作为事实依据）\n" + "\n".join(lines) + "\n"


def _clean_image_desc(content: str, limit: int = 120) -> str:
    """精简 VLM 图片描述，供 LLM 生成内联引用时识别图片内容。

    VLM 描述形如 "【图片内容】文字信息：…主体：…关键特征：…"，去掉标签、优先取"主体"核心描述。
    """
    if not content:
        return ""
    c = content.replace("【图片内容】", "").strip()
    for tag in ("主体：", "主体:"):
        if tag in c:
            c = c.split(tag, 1)[1].strip()
            break
    if len(c) > limit:
        c = c[:limit] + "…"
    return c


class CustomEmbeddings:
    """OpenAI 兼容的 Embedding 封装（与 rag_service 完全一致）"""

    def __init__(self, model_name: str, api_key: str, api_base: str, dimensions: int):
        self.model_name = model_name
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.dimensions = dimensions

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
                dimensions=self.dimensions,
                encoding_format="float",
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error("嵌入生成失败: %s", e)
            raise


def _ensure_database() -> None:
    """确保 Milvus 的 mildoc 数据库存在（pymilvus 不会自动建库）"""
    uri = f"http://{_cfg('MILVUS_HOST')}:{_cfg('MILVUS_PORT')}"
    user = _cfg("MILVUS_USER")
    password = _cfg("MILVUS_PASSWORD")
    db = _cfg("MILVUS_DATABASE", "mildoc")
    tmp = MilvusClient(uri=uri, user=user, password=password, db_name="default")
    existing = tmp.list_databases()
    if db not in existing:
        logger.info("创建 Milvus 数据库: %s", db)
        tmp.create_database(db)
    else:
        logger.info("Milvus 数据库已存在: %s", db)


def _rerank_dashscope(query: str, documents: List[str], top_n: int,
                      api_key: str, model_name: str, endpoint: str) -> List[Dict[str, Any]]:
    """调用阿里百炼 rerank（与 rerank_service._rerank_dashscope 行为一致）"""
    import requests

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data = {
        "model": model_name,
        "input": {"query": query, "documents": documents},
        "parameters": {"return_documents": True, "top_n": top_n},
    }
    resp = requests.post(endpoint, headers=headers, json=data, timeout=30)
    resp.raise_for_status()
    result = resp.json()
    out: List[Dict[str, Any]] = []
    if "output" in result and "results" in result["output"]:
        for item in result["output"]["results"]:
            document = item.get("document", {})
            content = document.get("text", "") if isinstance(document, dict) else str(document)
            out.append({
                "index": item.get("index", 0),
                "content": content,
                "relevance_score": float(item.get("relevance_score", 0.0)),
            })
    return out


# ------------------------------------------------------------------ #
#  父子归组工具函数（hybrid 模式专用）
# ------------------------------------------------------------------ #

_OUTPUT_FIELDS = [
    "doc_name", "doc_path_name", "doc_type", "content",
    "embedding_model", "chunk_seq",
]


def _group_by_parent(hits: List[Dict[str, Any]],
                     top_parents: int = 3,
                     chunks_per_parent: int = 5) -> List[Dict[str, Any]]:
    """按 doc_path_name 分组，取 top-N 父文档的 chunk 作为上下文

    Args:
        hits: hybrid_search 返回的原始命中列表（每项含 entity 字段）
        top_parents: 保留几个父文档（按最高分 chunk 代表）
        chunks_per_parent: 每个父文档最多取几条 chunk

    Returns:
        归组后的 chunk 列表（已按父文档得分降序、组内 chunk_seq 升序排列）
    """
    # 按 doc_path_name 分组
    parent_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for hit in hits:
        entity = hit.get("entity", {})
        doc_path = entity.get("doc_path_name", "")
        parent_groups[doc_path].append({
            "id": hit.get("id"),
            "distance": hit.get("distance"),
            "doc_name": entity.get("doc_name", ""),
            "doc_path_name": doc_path,
            "doc_type": entity.get("doc_type", ""),
            "content": entity.get("content", ""),
            "embedding_model": entity.get("embedding_model", ""),
            "chunk_seq": entity.get("chunk_seq", 0),
        })

    # 每个父文档取代表分数（该组内最高 distance）
    parent_scores = []
    for doc_path, chunks in parent_groups.items():
        best_score = max(c["distance"] for c in chunks)
        parent_scores.append((doc_path, best_score, chunks))
    parent_scores.sort(key=lambda x: x[1], reverse=True)

    # 取 top-N 父文档，每个父文档取 top-M chunk
    grouped: List[Dict[str, Any]] = []
    for doc_path, _, chunks in parent_scores[:top_parents]:
        # 组内按 chunk_seq 排序（保证切片顺序连贯）
        chunks.sort(key=lambda c: c["chunk_seq"])
        for chunk in chunks[:chunks_per_parent]:
            grouped.append(chunk)

    logger.info(
        "父子归组: %d 个命中 → %d 个父文档 → %d 条上下文 chunk",
        len(hits), min(top_parents, len(parent_scores)), len(grouped),
    )
    return grouped


# ------------------------------------------------------------------ #
#  RAG 问答服务
# ------------------------------------------------------------------ #

class RAGQuery:
    """自包含 RAG 问答服务

    检索统一为混合检索（hybrid）：MilvusClient.hybrid_search 双路召回（dense + sparse）
    + 按 doc_path_name 父子归组 + rerank + 阈值过滤。hybrid 异常时自动降级为 dense-only。
    """

    def __init__(self):
        # 1) Embedding（与入库侧同一模型/维度，保证向量可对齐）
        self.embeddings = CustomEmbeddings(
            model_name=_cfg("LLM_EMBEDDING_MODEL_NAME", ""),
            api_key=_cfg("LLM_EMBEDDING_API_KEY", ""),
            api_base=_cfg("LLM_EMBEDDING_BASE_URL", ""),
            dimensions=int(_cfg("MILVUS_VECTOR_DIM", "768")),
        )
        # 预热 embedding，尽早暴露配置错误
        _ = self.embeddings.embed_query("测试")

        # 2) LLM 主模型 + 兜底模型（关闭思考，防止推理模型把预算吃光导致空回答）
        llm_kwargs = dict(
            model=_cfg("LLM_MODEL_NAME", ""),
            openai_api_key=_cfg("LLM_API_KEY", ""),
            openai_api_base=_cfg("LLM_BASE_URL", ""),
            temperature=0.1,
        )
        self.llm = ChatOpenAI(**llm_kwargs, max_tokens=2000)
        self.llm_no_think = ChatOpenAI(**llm_kwargs, max_tokens=1500,
                                       extra_body={"enable_thinking": False})

        # 3) 统一混合检索初始化
        self._init_hybrid_retriever()

        # 4) rerank 配置（两种模式共用）
        self.rerank_provider = (_cfg("RERANK_PROVIDER") or "").lower()
        self.rerank_api_key = _cfg("RERANK_API_KEY")
        self.rerank_model = _cfg("RERANK_MODEL_NAME")
        self.rerank_endpoint = _cfg("RERANK_ENDPOINT")
        self.rerank_threshold = float(os.getenv("WEB_RERANK_THRESHOLD") or _cfg("RERANK_THRESHOLD") or "0.1")
        self.rerank_enabled = bool(
            self.rerank_provider and self.rerank_api_key and self.rerank_model
        )

        # 5) 多模态（方案B，可选）：mm 检索服务 + 图片集合。
        # mm 服务不可用时静默降级（不影响纯文字问答），返回结果不带 images。
        self.mm_client = None
        self.image_api = None
        try:
            from mildoc_index.embedding.mm_client import MMEndpointClient
            from mildoc_index.store.milvus import MilvusImageAPI
            _mm = MMEndpointClient()
            if _mm.health():
                self.mm_client = _mm
                self.image_api = MilvusImageAPI()
                logger.info("多模态检索已启用（图片集合 %s）", self.image_api.collection_name)
            else:
                logger.info("mm 服务未就绪（%s），仅返回文字答案", _mm.base_url)
        except Exception as e:  # noqa: BLE001
            logger.info("多模态初始化失败，降级为纯文字问答: %s", e)

        logger.info("RAG 问答层初始化完成 (mode=hybrid, rerank=%s)", self.rerank_enabled)

    # ---- Hybrid 检索初始化（MilvusClient hybrid_search）----
    def _init_hybrid_retriever(self) -> None:
        _ensure_database()
        uri = f"http://{_cfg('MILVUS_HOST')}:{_cfg('MILVUS_PORT')}"
        self.milvus_client = MilvusClient(
            uri=uri,
            user=_cfg("MILVUS_USER"),
            password=_cfg("MILVUS_PASSWORD"),
            db_name=_cfg("MILVUS_DATABASE", "mildoc"),
        )
        self.collection_name = _cfg("MILVUS_COLLECTION", "mildoc_collection")
        self.vector_store = None  # hybrid 模式不用 LangChain vector store
        logger.info("Hybrid 检索模式初始化完成 (MilvusClient.hybrid_search)")

    # ---- Hybrid 检索初始化（MilvusClient hybrid_search）----
    def _init_hybrid_retriever(self) -> None:
        _ensure_database()
        uri = f"http://{_cfg('MILVUS_HOST')}:{_cfg('MILVUS_PORT')}"
        self.milvus_client = MilvusClient(
            uri=uri,
            user=_cfg("MILVUS_USER"),
            password=_cfg("MILVUS_PASSWORD"),
            db_name=_cfg("MILVUS_DATABASE", "mildoc"),
        )
        self.collection_name = _cfg("MILVUS_COLLECTION", "mildoc_collection")
        self.vector_store = None  # hybrid 模式不用 LangChain vector store
        logger.info("Hybrid 检索模式初始化完成 (MilvusClient.hybrid_search)")

    # ------------------------------------------------------------------
    #  多轮上下文：指代消解（把"它怎么装？"改写成独立可检索的查询）
    # ------------------------------------------------------------------

    def _condense_question(self, question: str, history: List[Dict[str, str]]) -> str:
        """用历史把带代词的追问改写成独立完整的检索查询。

        失败或异常时返回空串，调用方回退用原问题检索（不阻断问答）。
        """
        hist_lines = []
        for m in history:
            role = "用户" if m.get("role") == "user" else "客服"
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if len(content) > 300:
                content = content[:300] + "..."
            hist_lines.append(f"{role}: {content}")
        if not hist_lines:
            return ""
        prompt = CONDENSE_PROMPT_TEMPLATE.format(
            history="\n".join(hist_lines), question=question
        )
        try:
            # 用关闭思考的兜底模型：改写是简单抽取任务，不需要推理预算
            resp = self.llm_no_think.invoke(prompt)
            out = (getattr(resp, "content", "") or "").strip()
            # 只要第一行，并去掉可能的引号包裹
            out = out.split("\n")[0].strip().strip('"').strip("'").strip()
            return out
        except Exception as e:  # noqa: BLE001
            logger.warning("query 改写失败，回退原问题检索: %s", e)
            return ""

    # ------------------------------------------------------------------
    #  核心查询入口
    # ------------------------------------------------------------------

    def query(self, question: str, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        if not question or not question.strip():
            return {"success": False, "answer": "请输入有效的查询内容",
                    "error": "查询内容为空", "sources": []}

        try:
            # 多轮：检索前先做指代消解。检索必须只用改写后的独立查询——
            # 直接用原始代词（"它的电源怎么接"）会让向量召回命中无关内容。
            retrieve_query = question
            if history and _CONDENSE_QUERY:
                condensed = self._condense_question(question, history)
                if condensed:
                    retrieve_query = condensed
                    logger.info("多轮 query 改写: %s -> %s", question, condensed)

            # 第一步：统一混合检索路径
            final_docs = self._hybrid_retrieve(retrieve_query)

            if not final_docs:
                # 已在各自检索方法内处理了"无结果转人工"的情况
                # 即使文本无结果，也仍尝试多模态图片检索（有图就给图）
                return {
                    "success": False,
                    "answer": "抱歉，知识库中暂无相关信息，建议您转接人工客服获取帮助。",
                    "error": "未检索到相关内容",
                    "sources": [],
                    "images": self._search_images(retrieve_query),
                }

            # 第二步：收集命中分片关联图片（答案正文内联引用，编号 [图N]）
            inline_images = self._collect_inline_images(final_docs)

            # 第三步：组装 context（含可用图片清单，供 LLM 按 [图N] 引用）
            context_parts = [d["content"] for d in final_docs]
            if inline_images:
                img_lines = "\n".join(
                    f"[图{i}] {m['content']}" for i, m in inline_images.items()
                )
                context_parts.append(f"【可用图片】\n{img_lines}")
            context = "\n\n".join(context_parts)
            # 多轮：历史只注入给 LLM 消歧（检索已用改写后的独立查询）
            history_block = _format_history_block(history)
            prompt = PROMPT_TEMPLATE.format(
                context=context, question=question, history_block=history_block
            )
            from langchain_community.callbacks.manager import get_openai_callback
            with get_openai_callback() as cb:
                response = self.llm.invoke(prompt)
                if not (hasattr(response, "content") and response.content):
                    logger.warning("主模型 content 为空，启用兜底模型(关闭思考)重试")
                    response = self.llm_no_think.invoke(prompt)
                answer = ""
                if hasattr(response, "content") and response.content:
                    answer = response.content.strip()
                elif hasattr(response, "text") and response.text:
                    answer = response.text.strip()
                if not answer:
                    answer = "抱歉，AI 模型暂时无法生成回复，请稍后重试。"
                logger.info("Token 使用: 输入%d 输出%d", cb.prompt_tokens, cb.completion_tokens)

            # 第三步：组装来源（含该分片关联的图片，图文混排）
            sources = []
            for i, d in enumerate(final_docs):
                content_preview = d["content"]
                if len(content_preview) > 200:
                    content_preview = content_preview[:200] + "..."
                # hybrid 流程把 doc_path_name/doc_name 放在 metadata 子字典里；
                # 顶层取不到时回退到 metadata，保证 _get_source_images 能拿到 doc_path_name。
                meta = d.get("metadata") or {}
                doc_path_name = d.get("doc_path_name") or meta.get("doc_path_name", "")
                doc_name = d.get("doc_name") or meta.get("doc_name", "") or f"文档{i + 1}"
                doc_type = d.get("doc_type") or meta.get("doc_type", "unknown")
                sources.append({
                    "doc_name": doc_name,
                    "doc_path_name": doc_path_name,
                    "doc_type": doc_type,
                    "content_preview": content_preview,
                    "similarity_score": d.get("rerank_score"),
                    "chunk_seq": d.get("chunk_seq", 0),
                    "images": self._get_source_images(doc_path_name, d.get("chunk_seq", 0)),
                })

            return {
                "success": True,
                "answer": answer,
                "error": "",
                "sources": sources,
                "images": self._search_images(retrieve_query),
                # 答案正文内联图片映射：{N: {"image_path", "content"}}，N 对应 answer 里的 [图N]
                "image_map": {str(k): v for k, v in inline_images.items()},
            }

        except Exception as e:  # noqa: BLE001
            logger.error("查询服务失败: %s", e)
            return {"success": False, "answer": "",
                    "error": f"查询过程中发生错误：{e}", "sources": []}

    # ------------------------------------------------------------------
    #  多模态图片检索（方案B）
    #  问题文本 → mm embed → 独立图片集合 COSINE → image_path 列表
    #  失败/服务不可用 → 返回 []（不影响文字答案）
    # ------------------------------------------------------------------

    def _get_source_images(self, doc_path_name: str, chunk_seq: int) -> list:
        """取某文本分片关联的内联图片（图文混排）：按 doc_path_name+chunk_seq 查图片集合。

        返回 [{"image_path", "content"}, ...]；mm 服务不可用或查不到返回 []。
        """
        if not (self.image_api and doc_path_name):
            return []
        try:
            return self.image_api.query_by_chunk(doc_path_name, chunk_seq)
        except Exception as e:  # noqa: BLE001
            logger.warning("取分片关联图片失败（忽略）: %s", e)
            return []

    def _search_images(self, question: str) -> list:
        if not (self.mm_client and self.image_api):
            return []
        try:
            mm_vec = self.mm_client.embed_text(question)
            if not mm_vec:
                return []
            hits = self.image_api.search_images(mm_vec, limit=5)
            logger.info("多模态命中图片 %d 张", len(hits))
            return hits
        except Exception as e:  # noqa: BLE001
            logger.warning("多模态图片检索失败（忽略）: %s", e)
            return []

    def _collect_inline_images(self, final_docs) -> dict:
        """收集所有命中分片关联的图片，去重编号，供答案正文内联引用（[图N]）。

        返回 {index: {"image_path", "content"}}，index 从 1 开始（对应 answer 里的 [图N]）。
        只收集「有 content 描述」的图片，避免无描述的小图标占位。
        """
        inline: Dict[int, Dict[str, str]] = {}
        seen = set()
        for d in final_docs:
            meta = d.get("metadata") or {}
            doc_path = d.get("doc_path_name") or meta.get("doc_path_name", "")
            seq = d.get("chunk_seq", 0)
            for im in self._get_source_images(doc_path, seq):
                p = im.get("image_path", "")
                desc = _clean_image_desc(im.get("content", ""))
                if p and desc and p not in seen:
                    seen.add(p)
                    inline[len(inline) + 1] = {
                        "image_path": p,
                        "content": desc,
                    }
        return inline


    # ------------------------------------------------------------------
    #  Hybrid 检索路径：dense+sparse 双路 → 父子归组 → rerank
    # ------------------------------------------------------------------

    def _hybrid_retrieve(self, question: str) -> List[Dict[str, Any]]:
        """Hybrid 模式：hybrid_search 双路召回 → 父子归组 → rerank → 阈值过滤"""
        try:
            # 1) Dense 向量
            dense_vector = self.embeddings.embed_query(question)

            # 2) 构造双路 AnnSearchRequest
            req_dense = AnnSearchRequest(
                data=[dense_vector],
                anns_field="content_vector",
                param={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=20,
            )
            req_sparse = AnnSearchRequest(
                data=[question],  # BM25 函数自动将文本转为稀疏向量
                anns_field="sparse_vector",
                # 集合的 sparse 索引是 SPARSE_INVERTED_INDEX(BM25)，检索度量必须 BM25；
                # 用 IP 会报 "must use BM25 metric type" 导致 hybrid 整体失败
                param={"metric_type": "BM25"},
                limit=20,
            )

            # 3) Hybrid search（RRF 融合）
            res = self.milvus_client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[req_dense, req_sparse],
                ranker=RRFRanker(k=60),
                limit=20,
                output_fields=_OUTPUT_FIELDS,
            )

            # 4) 提取原始命中
            raw_hits = res[0] if res else []
            logger.info("[hybrid] 双路召回 %d 条候选", len(raw_hits))

            if not raw_hits:
                return []

            # 5) 父子归组（按 doc_path_name 分组，取 top-3 父文档 × 各 5 chunk）
            grouped = _group_by_parent(raw_hits, top_parents=3, chunks_per_parent=5)

            # 6) 转成统一格式给 rerank（与 legacy 的 Document.metadata 兼容）
            candidate_dicts = [
                {
                    "content": g["content"],
                    "chunk_seq": g.get("chunk_seq", 0),  # 图文混排：关联图片用
                    "metadata": {
                        "doc_name": g.get("doc_name", ""),
                        "doc_path_name": g.get("doc_path_name", ""),
                        "doc_type": g.get("doc_type", ""),
                        "rerank_score": None,  # 待 rerank 填充
                        "distance": g.get("distance"),
                    },
                }
                for g in grouped
            ]

            # 7) Rerank + 阈值过滤（复用逻辑）
            final_docs = self._apply_rerank_and_filter_dict(question, candidate_dicts)
            return final_docs

        except Exception as e:
            logger.error("[hybrid] 混合检索失败，回退到 legacy 单向量: %s", e)
            # 优雅降级：hybrid 失败时尝试 legacy 单向量
            return self._legacy_fallback(question)

    def _legacy_fallback(self, question: str) -> List[Dict[str, Any]]:
        """Hybrid 检索异常时的降级方案：用 MilvusClient 做 dense-only 搜索"""
        try:
            dense_vector = self.embeddings.embed_query(question)
            results = self.milvus_client.search(
                collection_name=self.collection_name,
                data=[dense_vector],
                anns_field="content_vector",
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=10,
                output_fields=_OUTPUT_FIELDS,
            )
            hits = results[0] if results else []
            candidate_dicts = []
            for hit in hits:
                e = hit.get("entity", {})
                candidate_dicts.append({
                    "content": e.get("content", ""),
                    "metadata": {
                        "doc_name": e.get("doc_name", ""),
                        "doc_path_name": e.get("doc_path_name", ""),
                        "doc_type": e.get("doc_type", ""),
                        "distance": hit.get("distance"),
                    },
                })
            return self._apply_rerank_and_filter_dict(question, candidate_dicts)
        except Exception as e2:
            logger.error("降级检索也失败: %s", e2)
            return []

    # ------------------------------------------------------------------
    #  Rerank + 阈值过滤（两种模式共用，两套输入格式适配）
    # ------------------------------------------------------------------

    def _apply_rerank_and_filter(self, question: str,
                                  docs) -> List[Dict[str, Any]]:
        """Legacy 格式：LangChain Document 对象列表 → rerank → 过滤 → 统一 dict"""
        if not docs:
            return []

        use_rerank = self.rerank_enabled
        if not use_rerank or len(docs) <= 1:
            # 无 rerank：直接取前 3
            result = []
            for i, d in enumerate(docs[:3]):
                meta = d.metadata if hasattr(d, "metadata") else {}
                result.append({
                    "content": d.page_content,
                    "doc_name": meta.get("doc_name", f"文档{i + 1}"),
                    "doc_path_name": meta.get("doc_path_name", ""),
                    "doc_type": meta.get("doc_type", "unknown"),
                    "rerank_score": None,
                })
            return result

        doc_contents = [d.page_content for d in docs]
        rerank_top_n = min(5, len(docs))
        reranked = _rerank_dashscope(
            question, doc_contents, rerank_top_n,
            self.rerank_api_key, self.rerank_model, self.rerank_endpoint,
        )
        if not reranked:
            logger.warning("重排序失败，使用原始检索结果")
            return [{"content": d.page_content,
                     "doc_name": (d.metadata if hasattr(d, "metadata") else {}).get("doc_name", ""),
                     "doc_path_name": (d.metadata if hasattr(d, "metadata") else {}).get("doc_path_name", ""),
                     "doc_type": (d.metadata if hasattr(d, "metadata") else {}).get("doc_type", "unknown"),
                     "rerank_score": None}
                    for d in docs[:3]]

        reranked_docs = []
        for r in reranked:
            idx = r["index"]
            if 0 <= idx < len(docs):
                original = docs[idx]
                if hasattr(original, "metadata"):
                    original.metadata["rerank_score"] = r["relevance_score"]
                reranked_docs.append(original)

        threshold = self.rerank_threshold
        top_docs = reranked_docs[:3]
        filtered = [
            d for d in top_docs
            if (d.metadata.get("rerank_score", 0) if hasattr(d, "metadata") else 0) >= threshold
        ]
        if filtered:
            logger.info("重排+过滤后选择 %d 个文档", len(filtered))
            return [
                {"content": d.page_content,
                 "doc_name": d.metadata.get("doc_name", ""),
                 "doc_path_name": d.metadata.get("doc_path_name", ""),
                 "doc_type": d.metadata.get("doc_type", "unknown"),
                 "rerank_score": d.metadata.get("rerank_score")}
                for d in filtered
            ]
        else:
            highest = (top_docs[0].metadata.get("rerank_score", 0)
                       if top_docs and hasattr(top_docs[0], "metadata") else 0)
            logger.warning("知识库无相关内容：最高相关性 %.4f < 阈值 %.4f", highest, threshold)
            # 返回空列表让上层返回"转人工"
            return []

    def _apply_rerank_and_filter_dict(self, question: str,
                                       docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Hybrid 格式：dict 列表（已有 metadata）→ rerank → 过滤 → 统一 dict"""
        if not docs:
            return []

        use_rerank = self.rerank_enabled
        if not use_rerank or len(docs) <= 1:
            return docs[:3]

        doc_contents = [d["content"] for d in docs]
        rerank_top_n = min(5, len(docs))
        reranked = _rerank_dashscope(
            question, doc_contents, rerank_top_n,
            self.rerank_api_key, self.rerank_model, self.rerank_endpoint,
        )
        if not reranked:
            logger.warning("重排序失败，使用原始检索结果")
            return docs[:3]

        reranked_docs = []
        for r in reranked:
            idx = r["index"]
            if 0 <= idx < len(docs):
                doc = docs[idx].copy()
                doc["rerank_score"] = r["relevance_score"]
                reranked_docs.append(doc)

        threshold = self.rerank_threshold
        top_docs = reranked_docs[:3]
        filtered = [d for d in top_docs if d.get("rerank_score", 0) >= threshold]
        if filtered:
            logger.info("重排+过滤后选择 %d 个文档", len(filtered))
            return filtered
        else:
            highest = top_docs[0].get("rerank_score", 0) if top_docs else 0
            logger.warning("知识库无相关内容：最高相关性 %.4f < 阈值 %.4f", highest, threshold)
            return []


# ---- 懒加载单例 ----
_service: Optional[RAGQuery] = None


def query_question(question: str, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    """对外暴露的问答入口（与 rag_service.query_question 调用方式兼容）

    history: 可选的多轮历史 [{"role": "user"|"assistant", "content": str}, ...]。
    传入时先做指代消解（改写检索查询），再把历史注入 prompt 供 LLM 消歧。
    不传则退化为单轮问答（与旧行为完全一致）。
    """
    global _service
    if _service is None:
        try:
            _service = RAGQuery()
        except Exception as e:  # noqa: BLE001
            logger.error("RAG 问答层初始化失败: %e", exc_info=e)
            return {
                "success": False,
                "answer": "知识库服务暂未就绪，请确认 Milvus 已启动且知识库已入库。",
                "error": str(e),
                "sources": [],
            }
    return _service.query(question, history=history)
