# -*- coding: utf-8 -*-
"""RAGAS 指标配置与评分执行。

指标（RAGAS 0.4.x，LLM-as-judge + 嵌入相似度）：
    faithfulness          忠实度：答案是否只基于检索上下文（无幻觉）
    answer_relevancy      答案相关性：是否答到点上（需 embeddings）
    context_precision     上下文精度：检索到的上下文有多少与问题相关
    context_recall        上下文召回：标准答案信息被检索到多少（需 ground_truth）
    answer_correctness    答案正确性：与标准答案的事实+语义一致（需 ground_truth）

评分模型：复用 DashScope 通义（OpenAI 兼容接口），与问答侧同源。
"""
import logging
from typing import List

logger = logging.getLogger("mildoc_rag_eval.metrics")

# 指标 -> (是否需要 ground_truth)
_METRIC_REGISTRY = {
    "faithfulness": ("faithfulness", False),
    "answer_relevancy": ("answer_relevancy", False),
    "context_precision": ("context_precision", False),
    "context_recall": ("context_recall", True),
    "answer_correctness": ("answer_correctness", True),
}

ALL_METRICS = list(_METRIC_REGISTRY.keys())


def _import_ragas():
    """RAGAS 0.4.3 的经典 API（import 可能带 DeprecationWarning，属正常）。"""
    from ragas.metrics import (  # noqa: F401
        faithfulness, answer_relevancy, context_precision,
        context_recall, answer_correctness,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    return {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "answer_correctness": answer_correctness,
        "LangchainLLMWrapper": LangchainLLMWrapper,
        "LangchainEmbeddingsWrapper": LangchainEmbeddingsWrapper,
        "ChatOpenAI": ChatOpenAI,
        "OpenAIEmbeddings": OpenAIEmbeddings,
    }


class _OpenAICompatEmbeddings:
    """与 langchain embeddings 接口兼容，但用原生 openai SDK 直连。

    背景：langchain-openai 1.1.x 的 OpenAIEmbeddings + openai SDK 2.5x 发往
    DashScope 的 embedding 请求会被 400 拒绝（input.contents 校验失败），
    而原生 `OpenAI().embeddings.create(input=...)` 正常（rag_query 同款实现）。
    """

    def __init__(self, model: str, api_key: str, api_base: str):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model = model

    def embed_documents(self, texts) -> List[List[float]]:
        resp = self.client.embeddings.create(
            model=self.model, input=list(texts), encoding_format="float")
        return [d.embedding for d in resp.data]

    async def aembed_documents(self, texts) -> List[List[float]]:
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    async def aembed_query(self, text: str) -> List[float]:
        return self.embed_query(text)


def build_judge() -> tuple:
    """构造评分 LLM / Embeddings（读 mildoc_web/.env 已加载的环境变量）。

    - LLM：ChatOpenAI（DashScope OpenAI 兼容），max_tokens 给足（answer_correctness
      的提示词输出长，1024 会触发 LLMDidNotFinish）。
    - Embeddings：原生 openai SDK 封装（见 _OpenAICompatEmbeddings 注释）。
    """
    import os
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", ""),
        openai_api_key=os.getenv("LLM_API_KEY", ""),
        openai_api_base=os.getenv("LLM_BASE_URL", ""),
        temperature=0,
        max_tokens=2048,
        # qwen3 系列默认 enable_thinking=true，此时 DashScope 会拒绝 n>1 的采样请求
        # （"The n parameter must be 1 when enable_thinking is true"），
        # 而 RAGAS 部分指标（如 answer_relevancy）会请求 n=3 做多次采样 → 400。
        # 评分是判别任务，不需要推理预算，显式关闭 thinking。
        extra_body={"enable_thinking": False},
    )
    embeddings = _OpenAICompatEmbeddings(
        model=os.getenv("LLM_EMBEDDING_MODEL_NAME", ""),
        api_key=os.getenv("LLM_EMBEDDING_API_KEY", ""),
        api_base=os.getenv("LLM_EMBEDDING_BASE_URL", ""),
    )
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


def build_metrics(names: List[str]) -> List:
    """按名称构造指标并绑定评分模型；过滤掉缺少 ground_truth 的指标。"""
    ragas = _import_ragas()
    llm, embeddings = build_judge()
    metrics = []
    for name in names:
        key, need_gt = _METRIC_REGISTRY[name]
        metric = ragas[key]
        metric.llm = llm
        metric.embeddings = embeddings
        metrics.append(metric)
        logger.info("启用指标: %s", name)
    return metrics
