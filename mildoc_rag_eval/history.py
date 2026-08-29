# -*- coding: utf-8 -*-
"""评估历史记录：每次运行的汇总指数持久化，支持趋势查看与对比。

存储：JSON 数组文件（默认 reports/eval_history.json，已被 .gitignore 忽略）。
每条记录：时间戳、数据集、样本数、指标、汇总均值、报告文件路径。
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

DEFAULT_HISTORY_FILE = "reports/eval_history.json"

_METRIC_CN = {
    "faithfulness": "忠实度", "answer_relevancy": "答案相关性",
    "context_precision": "上下文精度", "context_recall": "上下文召回",
    "answer_correctness": "答案正确性",
}


class HistoryStore:
    """评估历史 JSON 读写。"""

    def __init__(self, path: str = DEFAULT_HISTORY_FILE):
        self.path = Path(path)

    def load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def append(self, report: Dict[str, Any], report_path: str) -> Dict[str, Any]:
        """把一次评估的汇总写入历史，返回新记录。"""
        records = self.load()
        # ragas 偶发返回 nan（如评分 LLM 输出无法解析）→ 归一为 None，保证 JSON 合法
        aggregate = {
            k: (None if v is None or (isinstance(v, float) and v != v) else v)
            for k, v in report["aggregate"].items()
        }
        entry = {
            "id": len(records) + 1,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": Path(report["dataset"]).name,
            "samples_count": report["samples_count"],
            "metrics": report["metrics"],
            "aggregate": aggregate,
            "report": report_path,
        }
        records.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        return entry


def _fmt(v: Optional[float], width: int = 8) -> str:
    return f"{v:.4f}" if v is not None else "-".ljust(width - 1)


def _disp_width(s: str) -> int:
    """显示宽度（CJK 字符按双宽计），用于对齐中文表头。"""
    return sum(2 if ord(c) > 0x2E80 else 1 for c in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _disp_width(s))


def format_history_table(records: List[Dict[str, Any]],
                         limit: int = 20) -> str:
    """把历史渲染成控制台表格（含与上一次运行的差值 Δ）。"""
    if not records:
        return "（暂无评估记录）"
    shown = records[-limit:]
    metric_names: List[str] = []
    for r in shown:
        for m in r.get("metrics", []):
            if m not in metric_names:
                metric_names.append(m)

    # 列宽 = max(表头显示宽, 数据最长宽)
    col_widths = {m: max(_disp_width(_METRIC_CN.get(m, m)) + 2, 12) for m in metric_names}
    lines = [f"共 {len(records)} 次评估（显示最近 {len(shown)} 次）：", ""]
    header = (f"{_pad('#', 4)}{_pad('时间', 20)}{_pad('数据集', 30)}"
              f"{_pad('样本', 5)}" + "".join(
                  _pad(_METRIC_CN.get(m, m), col_widths[m]) for m in metric_names))
    lines.append(header)
    lines.append("-" * _disp_width(header))

    prev: Optional[Dict[str, Any]] = None
    for r in shown:
        row = (f"{_pad(str(r['id']), 4)}{_pad(r['timestamp'], 20)}"
               f"{_pad(r['dataset'][:28], 30)}{_pad(str(r['samples_count']), 5)}")
        for m in metric_names:
            cur = r.get("aggregate", {}).get(m)
            cell = _fmt(cur)
            if prev is not None and cur is not None:
                last = prev.get("aggregate", {}).get(m)
                if last is not None and abs(cur - last) >= 0.0005:
                    delta = cur - last
                    arrow = "↑" if delta > 0 else "↓"
                    cell += f"({arrow}{delta:+.3f})"
            row += _pad(cell, col_widths[m])
        lines.append(row)
        prev = r
    return "\n".join(lines)


def format_history_markdown(records: List[Dict[str, Any]]) -> str:
    """把历史渲染成 Markdown 趋势表（供 eval_history.md 使用）。"""
    if not records:
        return "（暂无评估记录）"
    metric_names: List[str] = []
    for r in records:
        for m in r.get("metrics", []):
            if m not in metric_names:
                metric_names.append(m)
    lines = ["# MilDoc RAG 评估历史", "",
             f"共 {len(records)} 次评估，时间倒序查看：", ""]
    lines.append("| # | 时间 | 数据集 | 样本 |" + "".join(
        f" {_METRIC_CN.get(m, m)} |" for m in metric_names) + " 报告 |")
    lines.append("|---|------|--------|------|" +
                 "".join(f"---|" for _ in metric_names) + "------|")
    for r in reversed(records):
        cells = (f"{r['id']} | {r['timestamp']} | {r['dataset']} "
                 f"| {r['samples_count']} |")
        for m in metric_names:
            cells += f" {_fmt(r.get('aggregate', {}).get(m))} |"
        cells += f" `{r.get('report', '')}` |"
        lines.append(f"| {cells}")
    return "\n".join(lines)
