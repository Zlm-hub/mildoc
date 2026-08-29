"""
MilDoc RAG 基线测量脚本（改前快照）

用途：在混合检索改造前，测量当前 dense-only / IVF_FLAT 方案的基线指标，
为后续优化提供可对比的量化数据。

测量指标：
  1. 检索 P95 / P99 / 平均延迟（ms）
  2. 召回率 Recall@k（需标注问答集）
  3. 集合统计（文档数、chunk 数、向量维度、索引类型）

使用方式：
  cd mildoc_202601
  uv run docs/eval_baseline.py                          # 用内置测试问题集
  uv run docs/eval_baseline.py --questions my_qa.json   # 用自定义问答集

输出：
  docs/baseline_report_<timestamp>.json（可直接与优化后报告 diff 对比）

前置：
  - Milvus 已启动（本地 127.0.0.1:19531 或服务器地址）
  - 已有入库数据（集合非空）
  - pymilvus + openai 已安装（项目依赖内含）

问答集格式（JSON）：
  [
    {
      "question": "用户问题",
      "expected_doc_path_names": ["期望命中的 doc_path_name"],
      "expected_keywords": ["答案中应包含的关键词"]
    }
  ]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---- 项目根定位 ----
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_INDEX_ENV = _PROJECT_ROOT / "mildoc_index" / ".env"
_WEB_ENV = _PROJECT_ROOT / "mildoc_web" / ".env"


def _load_env() -> None:
    """加载 Milvus 连接配置（优先 web .env，fallback index .env）"""
    from dotenv import load_dotenv
    for env_path in (_WEB_ENV, _INDEX_ENV):
        if env_path.exists():
            load_dotenv(env_path, override=True)
            break


# 内置测试问题集（覆盖：语义查询、关键词/编号查询、模糊查询）
BUILTIN_QA: List[Dict[str, Any]] = [
    {
        "question": "系统支持哪些文档格式？",
        "category": "semantic",
        "expected_keywords": ["PDF", "Word", "Excel", "PowerPoint", "Markdown"],
    },
    {
        "question": "如何上传文档？",
        "category": "semantic",
        "expected_keywords": ["上传", "MinIO", "桶", "管理后台"],
    },
    {
        "question": "MilDoc 是什么？",
        "category": "semantic",
        "expected_keywords": ["知识库", "企业", "文档", "智能", "检索"],
    },
    {
        "question": "向量数据库用什么？",
        "category": "keyword",
        "expected_keywords": ["Milvus", "向量", "IVF_FLAT", "COSINE"],
    },
    {
        "question": "embedding 模型是什么？",
        "category": "keyword",
        "expected_keywords": ["qwen3.7", "text-embedding", "768"],
    },
]


class BaselineEvaluator:
    """基线评测器——直连 Milvus，不走 LangChain，测纯检索性能"""

    def __init__(self, top_k: int = 10) -> None:
        from pymilvus import MilvusClient
        from openai import OpenAI

        self.top_k = top_k
        self.host = os.getenv("MILVUS_HOST", "127.0.0.1")
        self.port = os.getenv("MILVUS_PORT", "19531")
        self.user = os.getenv("MILVUS_USER", "root")
        self.password = os.getenv("MILVUS_PASSWORD", "")
        self.database = os.getenv("MILVUS_DATABASE", "mildoc")
        self.collection = os.getenv("MILVUS_COLLECTION", "mildoc_collection")
        self.vector_dim = int(os.getenv("MILVUS_VECTOR_DIM", "768"))
        self.embed_model = os.getenv("LLM_EMBEDDING_MODEL_NAME", "qwen3.7-text-embedding")
        self.embed_api_key = os.getenv("LLM_EMBEDDING_API_KEY", "")
        self.embed_base_url = os.getenv("LLM_EMBEDDING_BASE_URL", "")

        # Milvus 客户端
        uri = f"http://{self.host}:{self.port}"
        self.milvus = MilvusClient(
            uri=uri, user=self.user, password=self.password, db_name=self.database
        )

        # Embedding 客户端
        if self.embed_api_key and self.embed_base_url:
            self.embed_client = OpenAI(
                api_key=self.embed_api_key, base_url=self.embed_base_url
            )
        else:
            self.embed_client = None
            print("[WARN] 缺少 EMBEDDING_API_KEY 或 EMBEDDING_BASE_URL，将跳过向量检索测试")

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合元信息（文档数、chunk 数、索引类型等）"""
        info = self.milvus.describe_collection(collection_name=self.collection)
        stats = self.milvus.get_collection_stats(collection_name=self.collection)

        # 提取索引信息
        indexes = self.milvus.list_indexes(collection_name=self.collection)
        index_info = []
        for idx_name in indexes:
            idx_desc = self.milvus.describe_index(
                collection_name=self.collection, index_name=idx_name
            )
            index_info.append(idx_desc)

        # 行数
        row_count = stats.get("row_count", 0)

        return {
            "collection_name": self.collection,
            "database": self.database,
            "row_count": row_count,
            "fields": [f["name"] for f in info.get("fields", [])],
            "indexes": index_info,
            "vector_dim": self.vector_dim,
        }

    def embed_query(self, text: str) -> Optional[List[float]]:
        """将问题文本转为向量"""
        if not self.embed_client:
            return None
        try:
            resp = self.embed_client.embeddings.create(
                model=self.embed_model,
                input=text,
                dimensions=self.vector_dim,
                encoding_format="float",
            )
            return resp.data[0].embedding
        except Exception as e:
            print(f"[ERROR] Embedding 失败: {e}")
            return None

    def run_search(self, query_vector: List[float], limit: int = 10) -> tuple:
        """
        执行一次向量搜索，返回 (结果列表, 耗时_ms)
        结果列表: [{"id": ..., "doc_path_name": ..., "content": ..., "distance": ..., ...}, ...]
        """
        start = time.perf_counter()
        results = self.milvus.search(
            collection_name=self.collection,
            data=[query_vector],
            anns_field="content_vector",
            search_params={"metric_type": "COSINE", "params": {"nprobe": 64}},
            limit=limit,
            output_fields=["doc_name", "doc_path_name", "doc_type", "content", "embedding_model"],
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        hits = []
        if results and results[0]:
            for hit in results[0]:
                hits.append({
                    "id": hit.get("id"),
                    "doc_path_name": hit.get("entity", {}).get("doc_path_name", ""),
                    "doc_name": hit.get("entity", {}).get("doc_name", ""),
                    "content": hit.get("entity", {}).get("content", "")[:200],
                    "distance": hit.get("distance"),
                })
        return hits, elapsed_ms

    def evaluate_recall(self, qa_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        测量召回率：对每个问题做 top-k 检查，
        判断返回的 chunk 是否来自期望的文档（按 doc_path_name 匹配）
        以及内容是否包含期望关键词。
        """
        if not self.embed_client:
            return {"error": "Embedding 客户端未初始化，跳过召回率测试"}

        recall_results = []
        latencies: List[float] = []

        for qa in qa_list:
            question = qa["question"]
            expected_docs = set(qa.get("expected_doc_path_names", []))
            expected_keywords = qa.get("expected_keywords", [])

            vector = self.embed_query(question)
            if not vector:
                continue

            hits, ms = self.run_search(vector, limit=self.top_k)
            latencies.append(ms)

            # 召回判定
            hit_docs = {h["doc_path_name"] for h in hits}
            hit_content = " ".join([h["content"] for h in hits])

            doc_hit = bool(expected_docs & hit_docs) if expected_docs else None
            keyword_hits = sum(1 for kw in expected_keywords if kw.lower() in hit_content.lower())
            keyword_recall = keyword_hits / len(expected_keywords) if expected_keywords else None

            recall_results.append({
                "question": question,
                "category": qa.get("category", "unknown"),
                "latency_ms": round(ms, 2),
                "top_k": len(hits),
                "doc_hit": doc_hit,
                "keyword_recall": round(keyword_recall, 4) if keyword_recall is not None else None,
                "keyword_hit_count": keyword_hits,
                "keyword_total": len(expected_keywords),
                "hit_doc_path_names": list(hit_docs),
            })

        # 汇总统计
        latencies_sorted = sorted(latencies)
        valid_recalls = [r["keyword_recall"] for r in recall_results if r["keyword_recall"] is not None]
        doc_hit_rate = (
            sum(1 for r in recall_results if r["doc_hit"] is True) / len(recall_results)
            if recall_results else 0
        )

        summary = {
            "total_questions": len(qa_list),
            "tested_questions": len(recall_results),
            "avg_keyword_recall": round(statistics.mean(valid_recalls), 4) if valid_recalls else None,
            "min_keyword_recall": round(min(valid_recalls), 4) if valid_recalls else None,
            "max_keyword_recall": round(max(valid_recalls), 4) if valid_recalls else None,
            "doc_hit_rate": round(doc_hit_rate, 4),
            "latency": {
                "avg_ms": round(statistics.mean(latencies), 2) if latencies else None,
                "p50_ms": round(latencies_sorted[int(len(latencies_sorted) * 0.5)], 2) if latencies else None,
                "p95_ms": round(latencies_sorted[int(len(latencies_sorted) * 0.95)], 2) if latencies else None,
                "p99_ms": round(latencies_sorted[int(len(latencies_sorted) * 0.99)], 2) if latencies else None,
                "min_ms": round(min(latencies), 2) if latencies else None,
                "max_ms": round(max(latencies), 2) if latencies else None,
            },
        }

        return {"per_question": recall_results, "summary": summary}

    def latency_stress_test(self, rounds: int = 50) -> Dict[str, Any]:
        """纯延迟压力测试（固定查询向量，排除 embedding 耗时）"""
        if not self.embed_client:
            return {"error": "Embedding 客户端未初始化"}

        vector = self.embed_query("测试查询性能基准")
        if not vector:
            return {"error": "Embedding 失败"}

        latencies: List[float] = []
        for i in range(rounds):
            _, ms = self.run_search(vector, limit=10)
            latencies.append(ms)

        latencies_sorted = sorted(latencies)
        return {
            "rounds": rounds,
            "limit": 10,
            "index_type": "IVF_FLAT + COSINE (当前基线)",
            "metric": {
                "avg_ms": round(statistics.mean(latencies), 2),
                "p50_ms": round(latencies_sorted[int(len(latencies_sorted) * 0.5)], 2),
                "p95_ms": round(latencies_sorted[int(len(latencies_sorted) * 0.95)], 2),
                "p99_ms": round(latencies_sorted[int(len(latencies_sorted) * 0.99)], 2),
                "min_ms": round(min(latencies), 2),
                "max_ms": round(max(latencies), 2),
                "std_ms": round(statistics.stdev(latencies), 2) if len(latencies) > 1 else 0,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="MilDoc RAG 基线测量（改前快照）")
    parser.add_argument("--questions", type=str, default=None,
                        help="自定义问答集 JSON 文件路径（默认用内置集）")
    parser.add_argument("--top-k", type=int, default=10, help="检索 top-k（默认 10）")
    parser.add_argument("--stress-rounds", type=int, default=50,
                        help="延迟压力测试轮数（默认 50）")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="输出目录（默认 docs/）")
    args = parser.parse_args()

    _load_env()

    print("=" * 60)
    print("MilDoc RAG 基线测量（改前快照）")
    print("=" * 60)
    print(f"  Milvus: {os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}")
    print(f"  数据库: {os.getenv('MILVUS_DATABASE')}")
    print(f"  集合:   {os.getenv('MILVUS_COLLECTION')}")
    print(f"  向量维: {os.getenv('MILVUS_VECTOR_DIM')}")
    print(f"  Embed:  {os.getenv('LLM_EMBEDDING_MODEL_NAME')}")
    print()

    evaluator = BaselineEvaluator(top_k=args.top_k)

    # 1. 集合统计
    print("[1/3] 获取集合统计信息...")
    try:
        stats = evaluator.get_collection_stats()
        print(f"  行数:     {stats['row_count']}")
        print(f"  字段:     {stats['fields']}")
        print(f"  索引:     {json.dumps(stats['indexes'], ensure_ascii=False, indent=4)}")
    except Exception as e:
        print(f"  [ERROR] 获取集合信息失败: {e}")
        stats = {"error": str(e)}

    # 2. 召回率测试
    print(f"\n[2/3] 召回率测试（{args.top_k} 条问题, top-{args.top_k}）...")
    qa_list = BUILTIN_QA
    if args.questions:
        qpath = Path(args.questions)
        if qpath.exists():
            with open(qpath, "r", encoding="utf-8") as f:
                qa_list = json.load(f)
            print(f"  加载自定义问答集: {qpath} ({len(qa_list)} 条)")
        else:
            print(f"  [WARN] 文件不存在: {qpath}，使用内置集")

    try:
        recall_result = evaluator.evaluate_recall(qa_list)
        s = recall_result.get("summary", {})
        if s:
            print(f"  测试问题数: {s.get('tested_questions')}/{s.get('total_questions')}")
            print(f"  文档命中率: {s.get('doc_hit_rate')}")
            print(f"  关键词召回(均): {s.get('avg_keyword_recall')}")
            print(f"  关键词召回(最差): {s.get('min_keyword_recall')}")
            print(f"  关键词召回(最好): {s.get('max_keyword_recall')}")
            lat = s.get("latency", {})
            if lat:
                print(f"  检索延迟 P95: {lat.get('p95_ms')}ms")
                print(f"  检索延迟 P99: {lat.get('p99_ms')}ms")
                print(f"  检索延迟 均值: {lat.get('avg_ms')}ms")
    except Exception as e:
        print(f"  [ERROR] 召回率测试失败: {e}")
        recall_result = {"error": str(e)}

    # 3. 延迟压力测试
    print(f"\n[3/3] 延迟压力测试（{args.stress_rounds} 轮）...")
    try:
        stress = evaluator.latency_stress_test(rounds=args.stress_rounds)
        m = stress.get("metric", {})
        if m:
            print(f"  索引类型: {stress.get('index_type')}")
            print(f"  均值: {m.get('avg_ms')}ms | P50: {m.get('p50_ms')}ms | "
                  f"P95: {m.get('p95_ms')}ms | P99: {m.get('p99_ms')}ms")
            print(f"  范围: {m.get('min_ms')}ms ~ {m.get('max_ms')}ms | 标准差: {m.get('std_ms')}ms")
    except Exception as e:
        print(f"  [ERROR] 压力测试失败: {e}")
        stress = {"error": str(e)}

    # 输出报告
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "milvus_host": os.getenv("MILVUS_HOST"),
            "milvus_port": os.getenv("MILVUS_PORT"),
            "database": os.getenv("MILVUS_DATABASE"),
            "collection": os.getenv("MILVUS_COLLECTION"),
            "vector_dim": int(os.getenv("MILVUS_VECTOR_DIM", "768")),
            "embed_model": os.getenv("LLM_EMBEDDING_MODEL_NAME"),
            "index_type": "IVF_FLAT + COSINE (baseline)",
            "search_mode": "dense-only (single vector)",
            "top_k": args.top_k,
            "stress_rounds": args.stress_rounds,
        },
        "collection_stats": stats,
        "recall_test": recall_result,
        "latency_stress": stress,
    }

    out_dir = Path(args.output_dir) if args.output_dir else _PROJECT_ROOT / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"baseline_report_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"报告已保存: {out_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
