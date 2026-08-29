# mildoc_rag_eval · RAG 评估模块（RAGAS）

用 **RAGAS 0.4.3** 对 MilDoc 现有 RAG 问答链路做离线评估：用真实问题跑一遍检索+生成，再用 LLM-as-judge 打分。

**设计要点**：完全独立模块，不修改现有代码；依赖装在独立 venv `.venv-eval`，**不影响主环境 `.venv`**（主环境 langchain 1.1.x 与 ragas 需要的 1.2.x 有版本冲突，必须隔离）。

## 指标（RAGAS，0~1，越高越好）

| 指标 | 含义 | 需要标准答案 |
|---|---|---|
| `faithfulness` | 忠实度：答案是否只基于检索上下文（幻觉检测） | 否 |
| `answer_relevancy` | 答案相关性：是否答到点上 | 否 |
| `context_precision` | 上下文精度：检索结果里有多少是相关的 | 否 |
| `context_recall` | 上下文召回：标准答案信息被检索到多少 | 是 |
| `answer_correctness` | 答案正确性：与标准答案事实+语义一致性 | 是 |

评分模型 = 你的 DashScope 通义（读 `mildoc_web/.env` 的 `LLM_*`/`LLM_EMBEDDING_*`，与问答侧同源）。

## 首次安装（隔离 venv）

```bash
# Windows
mildoc_rag_eval\setup_eval.bat
# Linux
mildoc_rag_eval/setup_eval.sh
```

装 ragas==0.4.3 + langchain 1.2.x（`langchain-openai==1.1.10`、`langchain-community==0.4.1`，避开已知坑）。

## 准备数据集

JSON 数组（参考 `mildoc_rag_eval/data/eval_dataset.example.json`）：

```json
[
  {
    "question": "退货政策？",
    "reference_answer": "签收后 7 天内可无理由退货……",
    "reference_contexts": ["退货政策：……"]   
  }
]
```

- `reference_answer` 建议都填（不填会跳过 `context_recall`/`answer_correctness`）。
- 想跳过预测只评已有结果：数据里直接填 `answer`/`contexts`，加 `--no-predict`。

## 运行

```bash
# Windows
mildoc_rag_eval\run_eval.bat --dataset mildoc_rag_eval\data\eval_dataset.example.json --limit 3
# Linux
mildoc_rag_eval/run_eval.sh --dataset mildoc_rag_eval/data/eval_dataset.example.json --limit 3

# 等价直接命令（在项目根）
.venv-eval\Scripts\python -m mildoc_rag_eval.main --dataset ... --limit 3
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dataset` | 必填 | 数据集 JSON |
| `--limit N` | 0（全部） | 只评估前 N 条 |
| `--metrics` | 全部 5 项 | 逗号分隔选择指标 |
| `--no-predict` | 关 | 不调 RAG，只评数据集自带的 answer/contexts |
| `--output` | `reports/eval_report.json` | 报告输出（同时生成同名 `.md`） |
| `--history` | 关 | 查看评估历史（不跑评估，立即退出） |
| `--history-file` | `reports/eval_history.json` | 历史记录文件路径 |

## 评估记录（历史）

每次运行结束，**汇总指数会自动存档**到 `reports/eval_history.json`（时间戳、数据集、样本数、各指标均值；`reports/` 已 gitignore，不入库）。

查看历史趋势（控制台表格 + 自动生成 `reports/eval_history.md`）：

```bash
mildoc_rag_eval\run_eval.bat --history
```

趋势表每行一次评估，数值后带 `(↑/↓±差值)` 表示**与上次运行的变化**，方便跟踪优化前后的效果：

```
#   时间                数据集                        样本  忠实度     答案相关性   ...
1   2026-08-26 21:42   eval_dataset.example.json     1    0.0000     0.0000      ...
2   2026-08-26 22:10   eval_dataset.example.json     1    0.5000(↑+0.5000) ...
```

> 想分开记录不同数据集/方案的指数：用不同 `--history-file my_history.json` 各存一份即可。

## 输出

- `reports/eval_report.json`：逐条得分 + 汇总均值
- `reports/eval_report.md`：人读报告（汇总表 + 逐条明细）
- `reports/eval_history.json` + `.md`：历次汇总指数 + 趋势表

## 原理说明

- 复用 `mildoc_web/rag_query.py` 的 `RAGQuery`：评估模块在 import 时自动加载 `mildoc_web/.env`，Milvus/LLM/Embedding/Rerank 配置与问答侧完全一致。
- `query()` 返回的 `sources` 只有 200 字预览，不满足评估；通过**实例级方法包装** `_hybrid_retrieve` 截获完整检索上下文（真正喂给 LLM 的内容），不改动任何现有代码。
- 环境要求：Milvus 已启动、知识库已入库（`mildoc_index` 正常运行过）。
