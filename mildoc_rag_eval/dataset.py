# -*- coding: utf-8 -*-
"""评估数据集加载与校验。

数据集格式（JSON 数组，字段说明）：
    {
        "question":          "问题（必填）",
        "reference_answer":  "标准答案（推荐；缺失时跳过 answer_correctness / context_recall）",
        "reference_contexts": ["参考上下文（可选；缺失时 context_recall 无法计算）"],
        "answer":            "已生成的答案（可选；配合 --predict=off 只评不测）",
        "contexts":          ["已检索的上下文（可选；配合 --predict=off）"]
    }
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Any


class EvalDatasetError(Exception):
    """数据集格式错误"""


def load_dataset(path: str) -> List[Dict[str, Any]]:
    """加载并校验 JSON 数据集，返回规范化后的样本列表。"""
    p = Path(path)
    if not p.exists():
        raise EvalDatasetError(f"数据集文件不存在: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise EvalDatasetError(f"JSON 解析失败: {e}") from e

    if not isinstance(data, list) or not data:
        raise EvalDatasetError("数据集必须是非空 JSON 数组")

    samples: List[Dict[str, Any]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not str(item.get("question", "")).strip():
            raise EvalDatasetError(f"第 {i + 1} 条缺少 question 字段")
        samples.append({
            "question": str(item["question"]).strip(),
            "reference_answer": str(item.get("reference_answer", "")).strip() or None,
            "reference_contexts": [str(c) for c in (item.get("reference_contexts") or [])],
            "answer": str(item.get("answer", "")).strip() or None,
            "contexts": [str(c) for c in (item.get("contexts") or [])],
        })
    return samples


def to_ragas_dict(samples: List[Dict[str, Any]]) -> Dict[str, List]:
    """转成 RAGAS Dataset.from_dict 所需的列（question/answer/contexts/ground_truth）。"""
    return {
        "question": [s["question"] for s in samples],
        "answer": [s.get("answer") or "" for s in samples],
        "contexts": [s.get("contexts") or [] for s in samples],
        "ground_truth": [s.get("reference_answer") or "" for s in samples],
    }
