# -*- coding: utf-8 -*-
"""mildoc_rag_eval 命令行入口。

用法（在隔离 venv 中运行，见 README / setup_eval.*）：
    uv run --python .venv-eval python -m mildoc_rag_eval.main \
        --dataset data/eval_dataset.json \
        --limit 5 \
        --metrics faithfulness,answer_relevancy,context_precision \
        --output reports/eval_report.json

每次运行会自动把汇总指数记录到历史（默认 reports/eval_history.json）；
查看历史趋势：--history
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

# RAGAS 0.4.3 的 evaluate()/metrics 导入带 DeprecationWarning，属已知；屏蔽避免刷屏
warnings.filterwarnings("ignore", message=".*deprecated.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*deprecated.*", category=UserWarning)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("mildoc_rag_eval")

_METRIC_CN = {
    "faithfulness": "忠实度", "answer_relevancy": "答案相关性",
    "context_precision": "上下文精度", "context_recall": "上下文召回",
    "answer_correctness": "答案正确性",
}


def _parse_args():
    p = argparse.ArgumentParser(description="MilDoc RAG 评估（RAGAS）")
    p.add_argument("--dataset", help="评估数据集 JSON 路径（--history 模式下可省略）")
    p.add_argument("--limit", type=int, default=0, help="只评估前 N 条（0=全部）")
    p.add_argument("--metrics", default="faithfulness,answer_relevancy,context_precision,context_recall,answer_correctness",
                   help="逗号分隔指标，可选: " + ",".join([
                       "faithfulness", "answer_relevancy", "context_precision",
                       "context_recall", "answer_correctness"]))
    p.add_argument("--no-predict", action="store_true",
                   help="不调用 RAG 生成，直接评估数据集里已填好的 answer/contexts")
    p.add_argument("--output", default="reports/eval_report.json", help="报告输出路径（同时生成同名 .md）")
    p.add_argument("--history", action="store_true",
                   help="查看评估历史记录（不跑评估，立即退出）")
    p.add_argument("--history-file", default="reports/eval_history.json",
                   help="历史记录文件路径（默认 reports/eval_history.json）")
    return p.parse_args()


def _view_history(history_file: str) -> int:
    """查看历史模式：打印趋势表（含较上次差值）+ 生成 Markdown 趋势文件。"""
    from .history import HistoryStore, format_history_table, format_history_markdown
    store = HistoryStore(history_file)
    records = store.load()
    print("===== 评估历史 =====")
    print(format_history_table(records))
    md_path = Path(history_file).with_suffix(".md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(format_history_markdown(records), encoding="utf-8")
    print(f"\n趋势表已写入: {md_path}")
    return 0


def main() -> int:
    args = _parse_args()

    if args.history:
        return _view_history(args.history_file)

    if not args.dataset:
        print("错误: 缺少 --dataset（或使用 --history 查看历史）")
        return 2

    # 1) 数据集
    from .dataset import load_dataset, to_ragas_dict
    samples = load_dataset(args.dataset)
    if args.limit and args.limit > 0:
        samples = samples[:args.limit]
    logger.info("数据集加载: %d 条", len(samples))

    # 2) 预测（除非 --no-predict）
    if not args.no_predict:
        from .runner import RagPredictor
        predictor = RagPredictor()
        need_predict = [s for s in samples if not s.get("answer")]
        if need_predict:
            preds = predictor.predict_many([s["question"] for s in need_predict])
            for sample, pred in zip(need_predict, preds):
                sample["answer"] = pred["answer"]
                sample["contexts"] = pred["contexts"]
                sample["error"] = pred["error"] or ""
        else:
            logger.info("数据集已含 answer/contexts，跳过预测")
    else:
        logger.info("--no-predict：使用数据集自带 answer/contexts")

    # 3) 指标（剔除缺 ground_truth 的指标）
    from .metrics import build_metrics, ALL_METRICS
    has_gt = any(s.get("reference_answer") for s in samples)
    names = [m.strip() for m in args.metrics.split(",") if m.strip() in ALL_METRICS]
    if not has_gt:
        dropped = [m for m in names if m in ("context_recall", "answer_correctness")]
        if dropped:
            logger.warning("数据缺少 reference_answer，跳过指标: %s", ",".join(dropped))
        names = [m for m in names if m not in ("context_recall", "answer_correctness")]
    if not names:
        logger.error("没有可计算的指标（数据集需含 reference_answer 才能算全部 5 项）")
        return 2

    # 4) RAGAS 评分
    from datasets import Dataset
    from ragas import evaluate
    metrics = build_metrics(names)
    ds = Dataset.from_dict(to_ragas_dict(samples))
    result = evaluate(ds, metrics=metrics)
    df = result.to_pandas()

    # 5) 回填逐条得分
    for i, sample in enumerate(samples):
        row = df.iloc[i]
        sample["scores"] = {m: (None if row.get(m) is None else round(float(row[m]), 4))
                            for m in names}
    for s in samples:
        s.setdefault("scores", {m: None for m in names})

    # 6) 报告 + 记录历史
    from .report import build_result, write_json, write_markdown
    from .history import HistoryStore, format_history_table
    report = build_result(samples, names, args.dataset)
    out = Path(args.output)
    write_json(report, str(out))
    write_markdown(report, str(out.with_suffix(".md")))

    store = HistoryStore(args.history_file)
    store.append(report, str(out))

    print("\n===== 评估汇总 =====")
    for m in names:
        v = report["aggregate"].get(m)
        print(f"  {_METRIC_CN.get(m, m)} ({m}): {v}")
    print(f"报告: {out} / {out.with_suffix('.md')}")
    print(f"已记录历史: {args.history_file}")
    print("\n===== 历史趋势（含较上次差值 ↑/↓） =====")
    print(format_history_table(store.load(), limit=5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
