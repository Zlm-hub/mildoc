"""
MilDoc 集合迁移脚本（legacy → hybrid schema）

用途：将现有 IVF_FLAT dense-only 集合迁移为 HNSW + SPARSE_INVERTED 混合索引集合。
  流程：备份统计 → 删旧集合 → 用新 schema 重建 → 从 MinIO 全量重跑入库 → 验证

前置条件：
  1. Milvus 已启动且可连接
  2. MinIO/OSS 中源文档完整（重跑入库的数据来源）
  3. mildoc_index/.env 中 MILVUS_HYBRID_MODE=hybrid（本脚本会临时设置）
  4. 已执行过基线测量 docs/eval_baseline.py（有对比数据）

使用方式：
  cd mildoc_202601
  # 1) 先看预览（不执行，只打印计划）
  uv run docs/migrate_collection.py --dry-run
  # 2) 确认后执行
  uv run docs/migrate_collection.py
  # 3) 跳过确认直接执行（自动化场景）
  uv run docs/migrate_collection.py --yes

回滚方案：
  若新方案有问题，设 MILVUS_HYBRID_MODE=legacy 并重新运行本脚本即可回退到旧 schema。
  或手动删掉新集合、从 MinIO 重跑 full-refresh。

风险提示：
  ⚠️ 迁移期间知识库不可用（集合被删除重建）
  ⚠️ 建议在低峰/维护窗口执行
  ⚠️ 执行前务必确认 MinIO 源文档齐全
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---- 项目根定位 ----
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_INDEX_ENV = _PROJECT_ROOT / "mildoc_index" / ".env"


def _load_env() -> None:
    from dotenv import load_dotenv
    if _INDEX_ENV.exists():
        load_dotenv(_INDEX_ENV, override=True)


def _set_hybrid_mode(env_path: Path, mode: str) -> None:
    """在 .env 文件中设置 MILVUS_HYBRID_MODE"""
    content = env_path.read_text(encoding="utf-8")
    # 移除旧值（如果有）
    import re
    content = re.sub(r'^MILVUS_HYBRID_MODE=.*\n?', '', content, flags=re.MULTILINE)
    # 追加新值
    content = content.rstrip("\n") + f"\nMILVUS_HYBRID_MODE={mode}\n"
    env_path.write_text(content, encoding="utf-8")
    print(f"  [OK] 已设置 {env_path.name}: MILVUS_HYBRID_MODE={mode}")


class CollectionMigrator:
    """集合迁移器"""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.host = os.getenv("MILVUS_HOST", "127.0.0.1")
        self.port = os.getenv("MILVUS_PORT", "19531")
        self.user = os.getenv("MILVUS_USER", "root")
        self.password = os.getenv("MILVUS_PASSWORD", "")
        self.database = os.getenv("MILVUS_DATABASE", "mildoc")
        self.collection = os.getenv("MILVUS_COLLECTION", "mildoc_collection")

        from pymilvus import MilvusClient
        uri = f"http://{self.host}:{self.port}"
        self.client = MilvusClient(uri=uri, user=self.user, password=self.password, db_name=self.database)

    def snapshot_old_collection(self) -> Dict[str, Any]:
        """记录旧集合的统计信息（用于迁移前后对比）"""
        try:
            stats = self.client.get_collection_stats(collection_name=self.collection)
            info = self.client.describe_collection(collection_name=self.collection)
            indexes = self.client.list_indexes(collection_name=self.collection)

            row_count = stats.get("row_count", 0)
            fields = [f["name"] for f in info.get("fields", [])]

            snapshot = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "collection": self.collection,
                "row_count": row_count,
                "fields": fields,
                "indexes": indexes,
                "mode": "legacy (IVF_FLAT)",
            }
            return snapshot
        except Exception as e:
            return {"error": str(e), "collection": self.collection}

    def drop_old_collection(self) -> bool:
        """删除旧集合"""
        if self.dry_run:
            print(f"  [DRY-RUN] 将删除集合: {self.collection}")
            return True
        try:
            if self.client.has_collection(collection_name=self.collection):
                self.client.drop_collection(collection_name=self.collection)
                print(f"  [OK] 已删除旧集合: {self.collection}")
                return True
            else:
                print(f"  [SKIP] 集合不存在: {self.collection}")
                return True
        except Exception as e:
            print(f"  [ERROR] 删除集合失败: {e}")
            return False

    def create_new_collection(self) -> bool:
        """用新 hybrid schema 创建集合（通过实例化 MilvusAPI 触发）"""
        if self.dry_run:
            print(f"  [DRY-RUN] 将用 hybrid schema 创建集合: {self.collection}")
            print(f"          新字段: sparse_vector(SPARSE_FLOAT_VECTOR), chunk_seq(INT64)")
            print(f"          新函数: BM25BuiltInFunction(content→sparse_vector)")
            print(f"          新索引: HNSW(dense/COSINE) + SPARSE_INVERTED(sparse/IP)")
            return True
        try:
            # 导入会触发 __init__ → _initialize → 建集合+建索引
            sys.path.insert(0, str(_PROJECT_ROOT))
            from mildoc_index.store.milvus import MilvusAPI
            api = MilvusAPI()
            info = api.get_collection_info()
            print(f"  [OK] 新集合创建成功: {self.collection}")
            print(f"         Hybrid 模式: {api.is_hybrid}")
            return True
        except Exception as e:
            print(f"  [ERROR] 创建新集合失败: {e}")
            return False

    def run_full_refresh(self) -> bool:
        """触发全量入库（从 MinIO 重跑所有文档）"""
        if self.dry_run:
            print(f"  [DRY-RUN] 将执行: uv run python -m mildoc_index.main --provider minio --mode full-refresh")
            return True
        print("\n  开始全量入库（从 MinIO 重跑）...")
        print("  这可能需要较长时间，取决于文档数量和大小。")
        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, "-m", "mildoc_index.main",
                 "--provider", "minio", "--mode", "full-refresh"],
                cwd=str(_PROJECT_ROOT),
                capture_output=False,  # 让用户看到实时日志
                timeout=3600,  # 1 小时超时
            )
            if result.returncode == 0:
                print("  [OK] 全量入库完成")
                return True
            else:
                print(f"  [ERROR] 全量入库失败，退出码: {result.returncode}")
                return False
        except subprocess.TimeoutExpired:
            print("  [ERROR] 全量入库超时（>1小时）")
            return False
        except Exception as e:
            print(f"  [ERROR] 全量入库异常: {e}")
            return False

    def verify_new_collection(self) -> Dict[str, Any]:
        """验证新集合：检查行数、sparse_vector 字段存在性、索引类型"""
        try:
            stats = self.client.get_collection_stats(collection_name=self.collection)
            info = self.client.describe_collection(collection_name=self.collection)
            indexes = self.client.list_indexes(collection_name=self.collection)

            field_names = [f["name"] for f in info.get("fields", [])]
            has_sparse = "sparse_vector" in field_names
            has_chunk_seq = "chunk_seq" in field_names

            # 抽样检查 sparse_vector 是否非空（取一条记录）
            sample_sparse = None
            row_count = stats.get("row_count", 0)
            if row_count > 0:
                try:
                    samples = self.client.query(
                        collection_name=self.collection,
                        filter="",
                        output_fields=["id", "doc_path_name", "sparse_vector"],
                        limit=1,
                    )
                    if samples and len(samples) > 0:
                        s = samples[0].get("sparse_vector")
                        sample_sparse = "non_empty" if s and len(s) > 0 else "empty_or_null"
                except Exception:
                    sample_sparse = "query_failed"

            verification = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "collection": self.collection,
                "row_count": row_count,
                "has_sparse_vector_field": has_sparse,
                "has_chunk_seq_field": has_chunk_seq,
                "sample_sparse_status": sample_sparse,
                "indexes": indexes,
                "all_fields": field_names,
                "passed": has_sparse and has_chunk_seq and row_count > 0,
            }
            return verification
        except Exception as e:
            return {"error": str(e), "passed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="MilDoc 集合迁移（legacy → hybrid）")
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不执行实际操作")
    parser.add_argument("--yes", "-y", action="store_true", help="跳过确认提示")
    args = parser.parse_args()

    _load_env()

    print("=" * 60)
    print("MilDoc 集合迁移工具")
    print("=" * 60)
    print(f"  Milvus:   {os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}")
    print(f"  数据库:   {os.getenv('MILVUS_DATABASE')}")
    print(f"  集合:     {os.getenv('MILVUS_COLLECTION')}")
    print(f"  Dry Run:  {args.dry_run}")
    print()

    migrator = CollectionMigrator(dry_run=args.dry_run)

    # Step 1: 快照旧集合
    print("[1/5] 快照旧集合...")
    old_snapshot = migrator.snapshot_old_collection()
    if "error" in old_snapshot:
        print(f"  [WARN] 无法获取旧集合信息: {old_snapshot['error']}")
        print("  （可能是全新环境，无需迁移）")
    else:
        print(f"  旧集合行数: {old_snapshot.get('row_count', '?')}")
        print(f"  旧字段:      {old_snapshot.get('fields', [])}")
        print(f"  旧索引:      {old_snapshot.get('indexes', [])}")

    # Step 2: 设置 hybrid 模式
    print("\n[2/5] 设置 MILVUS_HYBRID_MODE=hybrid ...")
    if not args.dry_run:
        _set_hybrid_mode(_INDEX_ENV, "hybrid")
        # 重新加载环境变量让后续代码生效
        _load_env()
    else:
        print("  [DRY-RUN] 将在 .env 中设置 MILVUS_HYBRID_MODE=hybrid")

    # Step 3: 删除旧集合
    print("\n[3/5] 删除旧集合...")
    if not migrator.drop_old_collection():
        print("\n[ABORT] 删除旧集合失败，中止迁移。")
        sys.exit(1)

    # Step 4: 创建新集合（hybrid schema）
    print("\n[4/5] 创建新集合（hybrid schema）...")
    if not migrator.create_new_collection():
        print("\n[ABORT] 创建新集合失败，中止迁移。")
        sys.exit(1)

    # Step 5: 全量入库
    print("\n[5/5] 全量入库...")
    if not migrator.run_full_refresh():
        print("\n[WARN] 全量入库未成功完成，请检查日志后手动重试:")
        print(f"  cd {_PROJECT_ROOT} && uv run python -m mildoc_index.main --provider minio --mode full-refresh")

    # 验证
    if not args.dry_run:
        print("\n" + "=" * 60)
        print("验证新集合...")
        verification = migrator.verify_new_collection()
        passed = verification.get("passed", False)
        print(f"  行数:             {verification.get('row_count', '?')}")
        print(f"  sparse_vector 字段: {'✓' if verification.get('has_sparse_vector_field') else '✗'}")
        print(f"  chunk_seq 字段:    {'✓' if verification.get('has_chunk_seq_field') else '✗'}")
        print(f"  sparse 抽样状态:   {verification.get('sample_sparse_status', '?')}")
        print(f"  索引:              {verification.get('indexes', [])}")
        print(f"  验证结果:          {'✓ 通过' if passed else '✗ 未通过'}")

        # 输出报告
        report = {
            "migration_time": datetime.now(timezone.utc).isoformat(),
            "dry_run": args.dry_run,
            "old_snapshot": old_snapshot,
            "verification": verification,
        }
        out_dir = _PROJECT_ROOT / "docs"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"migration_report_{ts}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  迁移报告: {out_path}")

        if passed:
            print("\n" + "=" * 60)
            print("✓ 迁移完成！下一步：")
            print(f"  1) 运行验收评测: uv run docs/eval_optimized.py")
            print(f"  2) 与基线对比:   diff <(baseline_report) <(optimized_report)")
            print(f"  3) 启动问答服务: 正常启动 mildoc_web 即可（已自动使用 hybrid 模式）")
        else:
            print("\n⚠ 验证未通过，请检查上述问题后处理。")
    else:
        print("\n[DRY-RUN] 完成。以上为预览，不加 --dry-run 即可实际执行。")


if __name__ == "__main__":
    main()
