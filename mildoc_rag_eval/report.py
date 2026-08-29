# -*- coding: utf-8 -*-
"""评估报告输出：JSON（完整数据）+ Markdown（人读摘要）。"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

_METRIC_CN = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性",
    "context_precision": "上下文精度",
    "context_recall": "上下文召回",
    "answer_correctness": "答案正确性",
}


def _aggregate(samples: List[Dict[str, Any]], metric_names: List[str]) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for m in metric_names:
        vals = [s["scores"].get(m) for s in samples if s["scores"].get(m) is not None]
        agg[m] = round(sum(vals) / len(vals), 4) if vals else None
    return agg


def build_result(samples: List[Dict[str, Any]],
                 metric_names: List[str],
                 dataset_path: str) -> Dict[str, Any]:
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset_path,
        "samples_count": len(samples),
        "metrics": metric_names,
        "aggregate": _aggregate(samples, metric_names),
        "samples": samples,
    }


def write_json(result: Dict[str, Any], path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown(result: Dict[str, Any], path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# MilDoc RAG 评估报告")
    lines.append("")
    lines.append(f"- 生成时间：{result['generated_at']}")
    lines.append(f"- 数据集：`{result['dataset']}`")
    lines.append(f"- 样本数：{result['samples_count']}")
    lines.append("")
    lines.append("## 汇总（均值）")
    lines.append("")
    lines.append("| 指标 | 得分 (0~1) |")
    lines.append("|---|---|")
    for m in result["metrics"]:
        v = result["aggregate"].get(m)
        lines.append(f"| {_METRIC_CN.get(m, m)}（{m}） | {v if v is not None else '-'} |")
    lines.append("")
    lines.append("## 逐条明细")
    lines.append("")
    for i, s in enumerate(result["samples"], 1):
        lines.append(f"### {i}. {s['question']}")
        lines.append("")
        if s.get("reference_answer"):
            lines.append(f"- 标准答案：{s['reference_answer'][:100]}")
        if s.get("answer"):
            lines.append(f"- 生成答案：{s['answer'][:150]}")
        if s.get("error"):
            lines.append(f"- 错误：{s['error']}")
        score_str = " · ".join(
            f"{_METRIC_CN.get(m, m)}={s['scores'].get(m)}" for m in result["metrics"]
        )
        lines.append(f"- 得分：{score_str}")
        if s.get("contexts"):
            lines.append(f"- 检索上下文 {len(s['contexts'])} 条（每条截断显示）:")
            for c in s["contexts"][:5]:
                lines.append(f"  - {c[:120]}")
        lines.append("")
    p.write_text("\n".join(lines), encoding="utf-8")
