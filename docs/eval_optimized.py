"""
MilDoc RAG 验收评测脚本（优化后测量）

用途：在混合检索改造完成后，测量 hybrid + 父子归组方案的指标，
与基线报告（eval_baseline.py 输出）做 diff 对比，量化优化收益。

测量指标（与基线完全对称）：
  1. 检索 P95 / P99 / 平均延迟（ms）
  2. 召回率 Recall@k
  3. 集合统计（文档数、chunk 数、sparse_vector 状态、索引类型）

使用方式：
  cd mildoc_202601
  uv run docs/eval_optimized.py                           # 用内置测试问题集
  uv run docs/eval_optimized.py --questions my_qa.json      # 用自定义问答集
  uv run docs/eval_optimized.py --baseline baseline_xxx.json # 自动对比基线

输出：
  docs/optimized_report_<timestamp>.json
  若传了 --baseline，额外输出 docs/comparison_report_<timestamp>.json

前置：
  - 已执行迁移脚本 migrate_collection.py 并通过验证
  - Milvus 集合为 hybrid 模式（含 sparse_vector 字段）
  - pymilvus + openai 已安装
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---- 项目根定位 ----
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_INDEX_ENV = _PROJECT_ROOT / "mildoc_index" / ".env"
_WEB_ENV = _PROJECT_ROOT / "mildoc_web" / ".env"


def _load_env() -> None:
    from dotenv import load_dotenv
    for env_path in (_WEB_ENV, _INDEX_ENV):
        if env_path.exists():
            load_dotenv(env_path, override=True)
            break


# 内置测试问题集（与 eval_baseline.py 完全一致，保证可比性）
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
        "expected_keywords": ["Milvus", "向量", "HNSW", "COSINE"],
    },
    {
        "question": "embedding 模型是什么？",
        "category": "keyword",
        "expected_keywords": ["qwen3.7", "text-embedding", "768"],
    },
]


class OptimizedEvaluator:
    """优化后评测器——使用 hybrid_search 双路召回 + 父子归组"""

    def __init__(self, top_k: int = 10) -> None:
        from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker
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

        uri = f"http://{self.host}:{self.port}"
        self.milvus = MilvusClient(
            uri=uri, user=self.user, password=self.password, db_name=self.database
        )
        self._AnnSearchRequest = AnnSearchRequest
        self._RRFRanker = RRFRanker

        if self.embed_api_key and self.embed_base_url:
            self.embed_client = OpenAI(
                api_key=self.embed_api_key, base_url=self.embed_base_url
            )
        else:
            self.embed_client = None
            print("[WARN] 缺少 EMBEDDING_API_KEY 或 EMBEDDING_BASE_URL")

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合元信息"""
        info = self.milvus.describe_collection(collection_name=self.collection)
        stats = self.milvus.get_collection_stats(collection_name=self.collection)
        indexes = self.milvus.list_indexes(collection_name=self.collection)
        index_info = []
        for idx_name in indexes:
            idx_desc = self.milvus.describe_index(
                collection_name=self.collection, index_name=idx_name
            )
            index_info.append(idx_desc)

        field_names = [f["name"] for f in info.get("fields", [])]
        row_count = stats.get("row_count", 0)

        sparse_sample = None
        if row_count > 0:
            try:
                samples = self.milvus.query(
                    collection_name=self.collection,
                    filter="",
                    output_fields=["id", "sparse_vector"],
                    limit=1,
                )
                if samples and len(samples) > 0:
                    s = samples[0].get("sparse_vector")
                    sparse_sample = "non_empty" if s and len(s) > 0 else "empty_or_null"
            except Exception:
                sparse_sample = "query_failed"

        return {
            "collection_name": self.collection,
            "database": self.database,
            "row_count": row_count,
            "fields": field_names,
            "has_sparse_vector": "sparse_vector" in field_names,
            "has_chunk_seq": "chunk_seq" in field_names,
            "sparse_sample_status": sparse_sample,
            "indexes": index_info,
            "vector_dim": self.vector_dim,
        }

    def embed_query(self, text: str) -> Optional[List[float]]:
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

    def run_hybrid_search(self, question: str, limit: int = 20) -> tuple:
        """执行一次 hybrid_search（dense+sparse），返回 (结果列表, 耗时_ms)"""
        dense_vec = self.embed_query(question)
        if not dense_vec:
            return [], 0.0

        req_dense = self._AnnSearchRequest(
            data=[dense_vec],
            anns_field="content_vector",
            param={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=limit,
        )
        req_sparse = self._AnnSearchRequest(
            data=[question],
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=limit,
        )

        start = time.perf_counter()
        res = self.milvus.hybrid_search(
            collection_name=self.collection,
            reqs=[req_dense, req_sparse],
            ranker=self._RRFRanker(k=60),
            limit=limit,
            output_fields=[
                "doc_name", "doc_path_name", "doc_type", "content",
                "embedding_model", "chunk_seq",
            ],
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        hits = []
        raw = res[0] if res else []
        for hit in raw:
            e = hit.get("entity", {})
            hits.append({
                "id": hit.get("id"),
                "doc_path_name": e.get("doc_path_name", ""),
                "doc_name": e.get("doc_name", ""),
                "content": e.get("content", "")[:200],
                "distance": hit.get("distance"),
                "chunk_seq": e.get("chunk_seq", 0),
            })
        return hits, elapsed_ms

    def evaluate_recall(self, qa_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """测混合检索的召回率（与基线方法签名一致）"""
        if not self.embed_client:
            return {"error": "Embedding 客户端未初始化"}

        recall_results = []
        latencies: List[float] = []

        for qa in qa_list:
            question = qa["question"]
            expected_docs = set(qa.get("expected_doc_path_names", []))
            expected_keywords = qa.get("expected_keywords", [])

            hits, ms = self.run_hybrid_search(question, limit=20)
            latencies.append(ms)

            # 父子归组（与 rag_query.py 一致）
            parent_groups: Dict[str, List] = defaultdict(list)
            for h in hits:
                parent_groups[h["doc_path_name"]].append(h)

            parent_scores = [(dp, max(c["distance"] for c in chunks), chunks)
                             for dp, chunks in parent_groups.items()]
            parent_scores.sort(key=lambda x: x[1], reverse=True)

            grouped_hits = []
            for _, _, chunks in parent_scores[:3]:
                chunks.sort(key=lambda c: c["chunk_seq"])
                grouped_hits.extend(chunks[:5])

            hit_docs = {h["doc_path_name"] for h in grouped_hits}
            hit_content = " ".join([h["content"] for h in grouped_hits])

            doc_hit = bool(expected_docs & hit_docs) if expected_docs else None
            keyword_hits = sum(1 for kw in expected_keywords if kw.lower() in hit_content.lower())
            keyword_recall = keyword_hits / len(expected_keywords) if expected_keywords else None

            recall_results.append({
                "question": question,
                "category": qa.get("category", "unknown"),
                "latency_ms": round(ms, 2),
                "raw_hits": len(hits),
                "grouped_hits": len(grouped_hits),
                "parent_doc_count": min(3, len(parent_scores)),
                "doc_hit": doc_hit,
                "keyword_recall": round(keyword_recall, 4) if keyword_recall is not None else None,
                "keyword_hit_count": keyword_hits,
                "keyword_total": len(expected_keywords),
                "hit_doc_path_names": list(hit_docs),
            })

        latencies_sorted = sorted(latencies)
        valid_recalls = [r["keyword_recall"] for r in recall_results if r["keyword_recall"] is not None]
        doc_hit_rate = (
            sum(1 for r in recall_results if r["doc_hit"] is True) / len(recall_results)
            if recall_results else 0
        )

        return {
            "per_question": recall_results,
            "summary": {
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
        }

    def latency_stress_test(self, rounds: int = 50) -> Dict[str, Any]:
        """纯延迟压力测试（hybrid_search）"""
        if not self.embed_client:
            return {"error": "Embedding 客户端未初始化"}

        vector = self.embed_query("测试查询性能基准")
        if not vector:
            return {"error": "Embedding 失败"}

        latencies: List[float] = []
        for i in range(rounds):
            _, ms = self.run_hybrid_search("测试查询性能基准", limit=20)
            latencies.append(ms)

        latencies_sorted = sorted(latencies)
        return {
            "rounds": rounds,
            "limit": 20,
            "index_type": "HNSW(dense/COSINE) + SPARSE_INVERTED(sparse/IP) [optimized]",
            "search_mode": "hybrid (dense + sparse BM25)",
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


def _delta(new_val: Optional[float], old_val: Optional[float]) -> Optional[float]:
    """计算差值 (new - old)"""
    if new_val is None or old_val is None:
        return None
    return round(new_val - old_val, 4)


def _pct_change(new_val: Optional[float], old_val: Optional[float]) -> Optional[float]:
    """计算变化百分比（负值表示下降/更快，正值表示上升/更慢）"""
    if new_val is None or old_val is None or old_val == 0:
        return None
    return round((new_val - old_val) / old_val * 100, 2)


def compare_reports(baseline_path: str, optimized_path: str) -> Dict[str, Any]:
    """对比基线与优化后的报告，输出差异与判定"""
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)
    with open(optimized_path, "r", encoding="utf-8") as f:
        optimized = json.load(f)

    b_recall = baseline.get("recall_test", {}).get("summary", {})
    o_recall = optimized.get("recall_test", {}).get("summary", {})
    b_lat = baseline.get("latency_stress", {}).get("metric", {})
    o_lat = optimized.get("latency_stress", {}).get("metric", {})

    comparison = {
        "baseline_file": baseline_path,
        "optimized_file": optimized_path,
        "comparison_time": datetime.now(timezone.utc).isoformat(),
        "recall": {
            "baseline_avg_keyword_recall": b_recall.get("avg_keyword_recall"),
            "optimized_avg_keyword_recall": o_recall.get("avg_keyword_recall"),
            "delta": _delta(o_recall.get("avg_keyword_recall"), b_recall.get("avg_keyword_recall")),
            "baseline_doc_hit_rate": b_recall.get("doc_hit_rate"),
            "optimized_doc_hit_rate": o_recall.get("doc_hit_rate"),
            "delta_doc_hit": _delta(o_recall.get("doc_hit_rate"), b_recall.get("doc_hit_rate")),
        },
        "latency_p95": {
            "baseline_ms": b_lat.get("p95_ms"),
            "optimized_ms": o_lat.get("p95_ms"),
            "delta_ms": _delta(o_lat.get("p95_ms"), b_lat.get("p95_ms")),
            "improvement_pct": _pct_change(o_lat.get("p95_ms"), b_lat.get("p95_ms")),
        },
        "latency_p99": {
            "baseline_ms": b_lat.get("p99_ms"),
            "optimized_ms": o_lat.get("p99_ms"),
            "delta_ms": _delta(o_lat.get("p99_ms"), b_lat.get("p99_ms")),
            "improvement_pct": _pct_change(o_lat.get("p99_ms"), b_lat.get("p99_ms")),
        },
        "latency_avg": {
            "baseline_ms": b_lat.get("avg_ms"),
            "optimized_ms": o_lat.get("avg_ms"),
            "delta_ms": _delta(o_lat.get("avg_ms"), b_lat.get("avg_ms")),
            "improvement_pct": _pct_change(o_lat.get("avg_ms"), b_lat.get("avg_ms")),
        },
        "collection_stats": {
            "baseline_rows": baseline.get("collection_stats", {}).get("row_count"),
            "optimized_rows": optimized.get("collection_stats", {}).get("row_count"),
            "baseline_indexes": baseline.get("collection_stats", {}).get("indexes"),
            "optimized_indexes": optimized.get("collection_stats", {}).get("indexes"),
        },
        "verdict": "",
        "verdict_detail": "",
    }

    recalls_ok = comparison["recall"]["delta"] is not None and comparison["recall"]["delta"] >= 0
    latency_ok = comparison["latency_p95"]["improvement_pct"] is not None and comparison["latency_p95"]["improvement_pct"] <= 0

    if recalls_ok and latency_ok:
        comparison["verdict"] = "PASS"
        comparison["verdict_detail"] = "召回率不降、P95 延迟不增，优化有效"
    elif not recalls_ok:
        comparison["verdict"] = "NEEDS_REVIEW"
        comparison["verdict_detail"] = "召回率下降，需检查混合检索参数"
    else:
        comparison["verdict"] = "NEEDS_REVIEW"
        comparison["verdict_detail"] = "P95 延迟增加，需调 HNSW ef / RRF 权重"

    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="MilDoc RAG 验收评测（优化后测量）")
    parser.add_argument("--questions", type=str, default=None,
                        help="自定义问答集 JSON 文件路径（默认用内置集）")
    parser.add_argument("--top-k", type=int, default=10, help="兼容参数（hybrid 内部用 20）")
    parser.add_argument("--stress-rounds", type=int, default=50, help="延迟压力测试轮数")
    parser.add_argument("--baseline", type=str, default=None, help="基线报告 JSON 路径，自动对比")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录")
    args = parser.parse_args()

    _load_env()

    print("=" * 60)
    print("MilDoc RAG 验收评测（优化后）")
    print("=" * 60)
    print(f"  Milvus: {os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}")
    print(f"  集合:   {os.getenv('MILVUS_COLLECTION')}")
    print(f"  Embed:  {os.getenv('LLM_EMBEDDING_MODEL_NAME')}")
    print()

    evaluator = OptimizedEvaluator(top_k=args.top_k)

    print("[1/3] 获取集合统计信息...")
    try:
        stats = evaluator.get_collection_stats()
        print(f"  行数:           {stats['row_count']}")
        print(f"  字段:           {stats['fields']}")
        print(f"  sparse_vector:  {'✓' if stats['has_sparse_vector'] else '✗'}")
        print(f"  chunk_seq:      {'✓' if stats['has_chunk_seq'] else '✗'}")
        print(f"  sparse 抽样:    {stats['sparse_sample_status']}")
        if not stats['has_sparse_vector']:
            print("  [WARN] 未检测到 sparse_vector 字段，可能集合未迁移或模式非 hybrid")
    except Exception as e:
        print(f"  [ERROR] 获取集合信息失败: {e}")
        stats = {"error": str(e)}

    print(f"\n[2/3] 召回率测试（{args.top_k} 条问题, hybrid top-20 + 父子归组）...")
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

    print(f"\n[3/3] 延迟压力测试（{args.stress_rounds} 轮, hybrid）...")
    try:
        stress = evaluator.latency_stress_test(rounds=args.stress_rounds)
        m = stress.get("metric", {})
        if m:
            print(f"  索引类型: {stress.get('index_type')}")
            print(f"  检索模式: {stress.get('search_mode')}")
            print(f"  均值: {m.get('avg_ms')}ms | P50: {m.get('p50_ms')}ms | "
                  f"P95: {m.get('p95_ms')}ms | P99: {m.get('p99_ms')}ms")
            print(f"  范围: {m.get('min_ms')}ms ~ {m.get('max_ms')}ms | 标准差: {m.get('std_ms')}ms")
    except Exception as e:
        print(f"  [ERROR] 压力测试失败: {e}")
        stress = {"error": str(e)}

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "milvus_host": os.getenv("MILVUS_HOST"),
            "milvus_port": os.getenv("MILVUS_PORT"),
            "database": os.getenv("MILVUS_DATABASE"),
            "collection": os.getenv("MILVUS_COLLECTION"),
            "vector_dim": int(os.getenv("MILVUS_VECTOR_DIM", "768")),
            "embed_model": os.getenv("LLM_EMBEDDING_MODEL_NAME"),
            "index_type": "HNSW + SPARSE_INVERTED (optimized)",
            "search_mode": "hybrid (dense + sparse BM25) + parent grouping",
            "top_k_search": 20,
            "stress_rounds": args.stress_rounds,
        },
        "collection_stats": stats,
        "recall_test": recall_result,
        "latency_stress": stress,
    }

    out_dir = Path(args.output_dir) if args.output_dir else _PROJECT_ROOT / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"optimized_report_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"报告已保存: {out_path}")

    if args.baseline:
        bpath = Path(args.baseline)
        if bpath.exists():
            comparison = compare_reports(str(bpath), str(out_path))
            comp_path = out_dir / f"comparison_report_{ts}.json"
            with open(comp_path, "w", encoding="utf-8") as f:
                json.dump(comparison, f, ensure_ascii=False, indent=2, default=str)
            print(f"对比报告:   {comp_path}")
            print(f"\n{'=' * 60}")
            print("对比结论：")
            print(f"  召回率(关键词) 差值:  {comparison['recall']['delta']}")
            print(f"  P95 延迟(优化-基线):  {comparison['latency_p95']['delta_ms']}ms "
                  f"({comparison['latency_p95']['improvement_pct']}%)")
            print(f"  P99 延迟(优化-基线):  {comparison['latency_p99']['delta_ms']}ms "
                  f"({comparison['latency_p99']['improvement_pct']}%)")
            print(f"  判定: {comparison['verdict']} - {comparison['verdict_detail']}")
        else:
            print(f"  [WARN] 基线文件不存在: {bpath}")

    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
