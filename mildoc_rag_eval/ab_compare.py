# -*- coding: utf-8 -*-
"""检索策略 A/B 对比（消融实验）

量化每个检索组件的增量价值。三组策略共用同一数据集、同一 LLM、同一 prompt，
只有「召回方式」与「是否 rerank」不同，其余处理链路（父子归组 → 阈值过滤 →
prompt 组装 → 生成）完全一致，保证差异可归因。

    dense          纯向量检索（dense-only，无 rerank）
    hybrid         混合检索（dense + sparse BM25 + RRF，无 rerank）
    hybrid_rerank  混合检索 + rerank 精排（线上默认配置）

用法：
    .venv-eval/Scripts/python.exe -m mildoc_rag_eval.ab_compare \
        --dataset mildoc_rag_eval/data/eval_dataset_h3c.json \
        --output reports/ab_compare.json

实现约束（不修改 rag_query 源码）：
- rerank 开关：实例级覆盖 `RAGQuery.rerank_enabled`
- dense-only：实例级替换 `_hybrid_retrieve`，内部仍复用 `_group_by_parent`
  与 `_apply_rerank_and_filter_dict`，保证与 hybrid 路径的后续处理逐字一致
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger("mildoc_rag_eval.ab")

# 让 rag_query 的顶层 import `ssl_compat` 可解析（该模块在 mildoc_web 目录内）
_MILDOC_WEB_DIR = Path(__file__).resolve().parent.parent / "mildoc_web"
if str(_MILDOC_WEB_DIR) not in sys.path:
    sys.path.insert(0, str(_MILDOC_WEB_DIR))

from rag_query import RAGQuery, _group_by_parent, _OUTPUT_FIELDS  # noqa: E402

MODES = {
    "dense": "纯向量检索（dense-only，无 rerank）",
    "hybrid": "混合检索（dense + sparse BM25 + RRF，无 rerank）",
    "hybrid_rerank": "混合检索 + rerank 精排（线上默认）",
}

DEFAULT_METRICS = "context_precision,context_recall,answer_correctness,faithfulness"

_METRIC_CN = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性",
    "context_precision": "上下文精度",
    "context_recall": "上下文召回",
    "answer_correctness": "答案正确性",
}


class AblationPredictor:
    """按指定检索策略跑预测，其余链路与线上完全一致。"""

    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"未知模式: {mode}，可选: {list(MODES)}")
        self.mode = mode
        self._service = RAGQuery()
        # rerank 开关：实例级覆盖，不改源码
        self._service.rerank_enabled = mode == "hybrid_rerank"
        if mode == "dense":
            # 只替换召回方式，后续归组 / 过滤仍走原逻辑
            self._service._hybrid_retrieve = self._dense_retrieve
        logger.info("模式 %s 就绪（rerank=%s）", mode, self._service.rerank_enabled)

    def _dense_retrieve(self, question: str) -> List[Dict[str, Any]]:
        """dense-only 召回；与 _hybrid_retrieve 的差别仅在这一段。"""
        vec = self._service.embeddings.embed_query(question)
        res = self._service.milvus_client.search(
            collection_name=self._service.collection_name,
            data=[vec],
            anns_field="content_vector",
            search_params={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=20,
            output_fields=_OUTPUT_FIELDS,
        )
        raw_hits = res[0] if res else []
        if not raw_hits:
            return []
        grouped = _group_by_parent(raw_hits, top_parents=3, chunks_per_parent=5)
        candidates = [
            {
                "content": g.get("content", ""),
                "chunk_seq": g.get("chunk_seq", 0),
                "metadata": {
                    "doc_name": g.get("doc_name", ""),
                    "doc_path_name": g.get("doc_path_name", ""),
                    "doc_type": g.get("doc_type", ""),
                    "rerank_score": None,
                    "distance": g.get("distance"),
                },
            }
            for g in grouped
        ]
        return self._service._apply_rerank_and_filter_dict(question, candidates)

    def predict(self, question: str) -> Dict[str, Any]:
        """单条预测：返回 answer + 完整 contexts（截获喂给 LLM 的真实上下文）。"""
        captured: List[Dict[str, Any]] = []
        original = self._service._hybrid_retrieve

        def _wrapped(q):
            docs = original(q)
            captured.extend(docs)
            return docs

        self._service._hybrid_retrieve = _wrapped
        try:
            result = self._service.query(question)
        finally:
            self._service._hybrid_retrieve = original

        return {
            "answer": result.get("answer", ""),
            "contexts": [d.get("content", "") for d in captured if d.get("content")],
            "n_contexts": len(captured),
        }


def evaluate_mode(samples: List[Dict[str, Any]], preds: List[Dict[str, Any]],
                  metric_names: List[str]) -> Dict[str, Any]:
    """对某一模式的预测结果跑 RAGAS 评分，返回各指标均值。"""
    from datasets import Dataset
    from ragas import evaluate

    from .metrics import build_metrics

    payload = {
        "question": [s["question"] for s in samples],
        "answer": [p["answer"] for p in preds],
        "contexts": [p["contexts"] for p in preds],
        "ground_truth": [s.get("reference_answer") or "" for s in samples],
    }
    metrics = build_metrics(metric_names)
    ds = Dataset.from_dict(payload)
    result = evaluate(ds, metrics=metrics)
    df = result.to_pandas()

    agg: Dict[str, Any] = {}
    for m in metric_names:
        try:
            agg[m] = round(float(df[m].mean()), 4)
        except Exception:  # noqa: BLE001
            agg[m] = None
    return agg


def build_markdown(results: Dict[str, Dict[str, Any]], metric_names: List[str],
                   dataset_path: str, n_samples: int) -> str:
    """生成对比表 Markdown。"""
    lines = [
        "# 检索策略 A/B 对比报告",
        "",
        f"- 数据集：`{dataset_path}`（{n_samples} 条）",
        "- 控制变量：三组共用同一 LLM、同一 prompt、同一父子归组与阈值过滤逻辑，"
        "仅「召回方式」与「是否 rerank」不同",
        "",
        "## 模式说明",
        "",
        "| 模式 | 说明 |",
        "|---|---|",
    ]
    for mode, desc in MODES.items():
        if mode in results:
            lines.append(f"| `{mode}` | {desc} |")

    lines += ["", "## 汇总对比", "", "| 指标 | " +
              " | ".join(f"`{m}`" for m in results) + " |", "|---" * (len(results) + 1) + "|"]
    for m in metric_names:
        cn = _METRIC_CN.get(m, m)
        row = [f"{cn}（{m}）"]
        for mode in results:
            v = results[mode].get(m)
            row.append("-" if v is None else f"**{v:.4f}**")
        lines.append("| " + " | ".join(row) + " |")

    # 增量分析
    if "dense" in results and "hybrid" in results:
        lines += ["", "## 增量分析", ""]
        base = results["dense"]
        for mode in ("hybrid", "hybrid_rerank"):
            if mode not in results:
                continue
            cur = results[mode]
            parts = []
            for m in metric_names:
                b, c = base.get(m), cur.get(m)
                if b is None or c is None:
                    continue
                delta = c - b
                sign = "+" if delta >= 0 else ""
                parts.append(f"{_METRIC_CN.get(m, m)} {sign}{delta:.4f}")
            if parts:
                lines.append(f"- **{MODES[mode]}** 相对纯向量检索：{ '，'.join(parts) }")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="检索策略 A/B 对比（消融实验）")
    parser.add_argument("--dataset", required=True, help="评估数据集 JSON 路径")
    parser.add_argument("--modes", default="dense,hybrid,hybrid_rerank",
                        help=f"对比模式，逗号分隔，可选: {','.join(MODES)}")
    parser.add_argument("--metrics", default=DEFAULT_METRICS, help="评估指标，逗号分隔")
    parser.add_argument("--limit", type=int, default=0, help="只评估前 N 条（0=全部）")
    parser.add_argument("--output", default="reports/ab_compare.json", help="输出路径（同时生成 .md）")
    args = parser.parse_args()

    from .dataset import load_dataset

    samples = load_dataset(args.dataset)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    modes = [m.strip() for m in args.modes.split(",") if m.strip() in MODES]
    if not modes:
        logger.error("没有有效模式，可选: %s", list(MODES))
        return 2
    metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]

    results: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        logger.info("=" * 60)
        logger.info("模式 %s: %s", mode, MODES[mode])
        logger.info("=" * 60)
        predictor = AblationPredictor(mode)
        preds = []
        for i, s in enumerate(samples, 1):
            logger.info("[%s %d/%d] %s", mode, i, len(samples), s["question"][:50])
            preds.append(predictor.predict(s["question"]))
        results[mode] = evaluate_mode(samples, preds, metric_names)
        logger.info("模式 %s 得分: %s", mode, results[mode])

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "n_samples": len(samples),
        "metrics": metric_names,
        "results": results,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = build_markdown(results, metric_names, args.dataset, len(samples))
    out.with_suffix(".md").write_text(md, encoding="utf-8")

    print("\n===== A/B 对比汇总 =====")
    print(md)
    print(f"\n报告: {out} / {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
