"""
MilDoc Milvus API（入库侧）

统一混合检索 Schema（单一、不再区分 legacy/hybrid）：
  - 9 个业务语义字段（doc_name / doc_path_name / doc_type / doc_md5 /
    doc_length / content / content_vector / embedding_model / id）
  - chunk_seq(INT64)：同一 doc_path_name 内切片序号，父子归组排序用
  - sparse_vector(SPARSE_FLOAT_VECTOR)：BM25 稀疏向量，由内置 BM25 函数
    从 content 自动生成（入库时无需手动传）
  - 启用 enable_dynamic_field=True：未来新增标量字段不会因"未声明"而插入失败
  - 索引：content_vector -> HNSW(COSINE) 近似检索（快）；
          sparse_vector -> SPARSE_INVERTED_INDEX(IP)（BM25 倒排）

启用混合检索的前提：
  - Milvus >= 2.4（已确认 v2.6.7 支持 hybrid_search 与内置 BM25 函数）
  - 问答侧 mildoc_web/rag_query.py 使用 hybrid_search 双路召回 + 父子归组

Schema 自动维护：
  - 集合不存在 -> 按最新 schema 创建 + 建索引 + 加载
  - 集合已存在但 schema 不一致（缺 chunk_seq / sparse_vector / 未开动态字段 /
    索引不是 HNSW+SPARSE）-> 删除并重建（字段重新定义）
  - 集合已是最新 -> 跳过重建，仅确保索引存在
"""

from enum import Enum
from typing import List
from pymilvus import MilvusClient, DataType, Function, FunctionType
import os
from dotenv import load_dotenv, find_dotenv
from ..logger.logging import setup_logging
from pprint import pprint
from dataclasses import dataclass, asdict, field

# 从本模块所在目录向上查找 .env，避免从项目根以 `python -m mildoc_index.main` 启动时加载不到配置
load_dotenv(find_dotenv())

logger = setup_logging()


@dataclass
class MilvusDocument:
    """文档向量数据（统一混合 schema）

    chunk_seq：入库侧按切片顺序赋值（0-based），父子归组时按它排序保证连贯。
    sparse_vector：由 BM25 函数从 content 自动生成，入库时切勿手动传（会被剥离）。
    """
    doc_name: str                          # 文档名称
    doc_path_name: str                      # 文档路径（含名字）
    doc_type: str                           # 文档类型
    doc_md5: str                            # 文档MD5
    doc_length: int                         # 文档字节数
    content: str                            # 文档分段内容
    content_vector: list                    # 分段内容向量（dense, FLOAT_VECTOR）
    embedding_model: str                    # embedding模型名称
    # ---- 混合检索字段 ----
    chunk_seq: int = 0                      # 同一 doc_path_name 内切片序号（父子归组排序用）
    sparse_vector: dict = field(default_factory=dict)  # BM25 稀疏向量（自动生成，入库时剥离）
    image_paths: list = field(default_factory=list)    # 该文本分片关联的图片路径列表（布局感知，动态字段）


class MilvusDocumentField(str, Enum):
    ID = "id"                               # 主键ID
    DOC_NAME = "doc_name"                   # 文档名称
    DOC_PATH_NAME = "doc_path_name"         # 文档路径（含名字）
    DOC_TYPE = "doc_type"                   # 文档类型
    DOC_MD5 = "doc_md5"                     # 文档MD5
    DOC_LENGTH = "doc_length"               # 文档字节数
    CONTENT = "content"                     # 文档分段内容
    CONTENT_VECTOR = "content_vector"       # 分段内容向量（dense）
    EMBEDDING_MODEL = "embedding_model"     # embedding模型名称
    # ---- 混合检索新增 ----
    CHUNK_SEQ = "chunk_seq"                 # 切片序号
    SPARSE_VECTOR = "sparse_vector"         # BM25 稀疏向量


def _ensure_database_exists(host: str, port: str, user: str, password: str, db_name: str) -> None:
    """确保 Milvus 数据库存在（不存在则自动创建）。

    容器重置后数据库会丢；代码约定只建集合不建库，因此在连接前自动补建，
    避免 `database not found` 启动失败。
    """
    tmp = MilvusClient(
        uri=f"http://{host}:{port}", user=user, password=password, db_name="default")
    if db_name not in tmp.list_databases():
        tmp.create_database(db_name)
        logger.info("已自动创建 Milvus 数据库: %s", db_name)


class MilvusAPI:
    def __init__(self):
        """初始化Milvus客户端连接"""
        self.database_name = os.getenv("MILVUS_DATABASE")
        self.collection_name = os.getenv("MILVUS_COLLECTION")
        self.index_name = os.getenv("MILVUS_INDEX_NAME")
        self.vector_dim = int(os.getenv("MILVUS_VECTOR_DIM"))
        self.sparse_index_name = (self.index_name or "mildoc_vector") + "_sparse"

        if not self.database_name or not self.collection_name or not self.index_name or not self.vector_dim:
            logger.error("Milvus配置错误")
            raise ValueError("Milvus配置错误")

        # 确保数据库存在（容器重置后库会丢；代码只建集合不建库，这里自动补）
        _ensure_database_exists(os.getenv('MILVUS_HOST'), os.getenv('MILVUS_PORT'),
                                os.getenv('MILVUS_USER'), os.getenv('MILVUS_PASSWORD'),
                                self.database_name)

        # 创建客户端连接，指定数据库
        self.client = MilvusClient(
            uri=f"http://{os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}",
            user=os.getenv('MILVUS_USER'),
            password=os.getenv('MILVUS_PASSWORD'),
            db_name=self.database_name
        )

        init_result = self._initialize()
        if not init_result:
            logger.error("Milvus初始化失败")
            raise ValueError("Milvus初始化失败")

    # ------------------------------------------------------------------ #
    #  Schema 定义（统一混合 schema，单一来源）
    # ------------------------------------------------------------------ #

    def _build_schema(self):
        """构建统一混合检索 schema（含 BM25 函数 + 动态字段）"""
        schema = self.client.create_schema(
            auto_id=True,
            enable_dynamic_field=True
        )

        # ---- 公共业务字段 ----
        schema.add_field(
            field_name=MilvusDocumentField.ID.value,
            datatype=DataType.INT64,
            is_primary=True,
            auto_id=True
        )
        schema.add_field(
            field_name=MilvusDocumentField.DOC_NAME.value,
            datatype=DataType.VARCHAR,
            max_length=500
        )
        schema.add_field(
            field_name=MilvusDocumentField.DOC_PATH_NAME.value,
            datatype=DataType.VARCHAR,
            max_length=1000
        )
        schema.add_field(
            field_name=MilvusDocumentField.DOC_TYPE.value,
            datatype=DataType.VARCHAR,
            max_length=50
        )
        schema.add_field(
            field_name=MilvusDocumentField.DOC_MD5.value,
            datatype=DataType.VARCHAR,
            max_length=32
        )
        schema.add_field(
            field_name=MilvusDocumentField.DOC_LENGTH.value,
            datatype=DataType.INT64
        )
        schema.add_field(
            field_name=MilvusDocumentField.CONTENT.value,
            datatype=DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,  # BM25 函数要求输入字段开启分词
        )
        schema.add_field(
            field_name=MilvusDocumentField.CONTENT_VECTOR.value,
            datatype=DataType.FLOAT_VECTOR,
            dim=self.vector_dim
        )
        schema.add_field(
            field_name=MilvusDocumentField.EMBEDDING_MODEL.value,
            datatype=DataType.VARCHAR,
            max_length=100
        )

        # ---- 混合检索字段 ----
        # 切片序号（父子归组排序用）
        schema.add_field(
            field_name=MilvusDocumentField.CHUNK_SEQ.value,
            datatype=DataType.INT64,
        )
        # BM25 稀疏向量字段（函数输出字段，必须显式声明）
        schema.add_field(
            field_name=MilvusDocumentField.SPARSE_VECTOR.value,
            datatype=DataType.SPARSE_FLOAT_VECTOR,
        )
        # BM25 内置函数：自动从 content 生成 sparse_vector
        bm25_fn = Function(
            name="bm25_content",
            input_field_names=["content"],
            output_field_names=["sparse_vector"],
            function_type=FunctionType.BM25,
        )
        schema.add_function(bm25_fn)
        logger.info("已注册 BM25 函数 (content -> sparse_vector)")
        return schema

    def _create_collection_if_not_exists(self) -> bool:
        """集合不存在时按最新 schema 创建（含 BM25 函数 + 动态字段）"""
        try:
            if self.client.has_collection(collection_name=self.collection_name):
                logger.info(f"集合 '{self.collection_name}' 已存在")
                return True

            schema = self._build_schema()
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema
            )
            logger.info(f"集合 '{self.collection_name}' 创建成功 (统一混合 schema)")
            return True

        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            return False

    def _schema_is_current(self) -> bool:
        """判断已存在的集合是否已是"最新" schema（决定是否需要重建）"""
        try:
            info = self.client.describe_collection(collection_name=self.collection_name)
        except Exception as e:
            logger.warning(f"无法读取集合 schema，将重建: {e}")
            return False
        fields = {f.get("name") for f in info.get("fields", [])}
        dynamic = bool(info.get("enable_dynamic_field"))
        has_new_fields = ("chunk_seq" in fields) and ("sparse_vector" in fields)
        return has_new_fields and dynamic

    def _ensure_collection(self) -> bool:
        """确保集合存在且 schema 最新；不一致则重建（字段重新定义）"""
        try:
            if not self.client.has_collection(collection_name=self.collection_name):
                return self._create_collection_if_not_exists()

            if self._schema_is_current():
                logger.info("集合 schema 已是最新，跳过重建")
                return True

            # schema 不一致：删除后用最新定义重建
            stats = self.client.get_collection_stats(collection_name=self.collection_name)
            row_count = stats.get("row_count", 0)
            if row_count > 0:
                logger.warning(
                    "集合 schema 与最新定义不一致，将删除并重建；"
                    "现有 %d 条向量将丢失，需重新入库", row_count
                )
            else:
                logger.info("集合 schema 与最新定义不一致（空集合），删除并重建")
            self.client.drop_collection(collection_name=self.collection_name)
            return self._create_collection_if_not_exists()

        except Exception as e:
            logger.error(f"确保集合存在失败: {e}")
            return False

    # ------------------------------------------------------------------ #
    #  索引创建（统一：HNSW(dense) + SPARSE_INVERTED(sparse)）
    # ------------------------------------------------------------------ #

    def _create_index_if_not_exists(self) -> bool:
        """创建索引（dense -> HNSW；sparse -> SPARSE_INVERTED_INDEX）"""
        try:
            indexes = self.client.list_indexes(collection_name=self.collection_name)
            if self.index_name in indexes and self.sparse_index_name in indexes:
                logger.info(f"索引 '{self.index_name}' / '{self.sparse_index_name}' 已存在")
                return True

            index_params = self.client.prepare_index_params()

            # Dense 向量 -> HNSW（近似搜索，快）
            index_params.add_index(
                field_name=MilvusDocumentField.CONTENT_VECTOR.value,
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
                index_name=self.index_name,
            )
            # Sparse 向量 -> SPARSE_INVERTED_INDEX（BM25 函数输出字段，索引度量必须用 BM25）
            index_params.add_index(
                field_name=MilvusDocumentField.SPARSE_VECTOR.value,
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={"drop_ratio_build": 0.2},
                index_name=self.sparse_index_name,
            )
            logger.info("索引策略: HNSW(dense/COSINE) + SPARSE_INVERTED(sparse/BM25)")

            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )
            logger.info(f"索引 '{self.index_name}' / '{self.sparse_index_name}' 创建成功")
            return True

        except Exception as e:
            logger.error(f"创建索引失败: {e}")
            return False

    def _load_collection(self) -> bool:
        """加载集合到内存"""
        try:
            self.client.load_collection(collection_name=self.collection_name)
            logger.info(f"集合 '{self.collection_name}' 加载成功")
            return True
        except Exception as e:
            logger.error(f"加载集合失败: {e}")
            return False

    def _initialize(self) -> bool:
        """初始化集合和索引（含 schema 一致性校验与自动重建）"""
        logger.info("开始初始化Milvus...")

        if not self._ensure_collection():
            return False
        if not self._create_index_if_not_exists():
            return False
        if not self._load_collection():
            return False

        logger.info("Milvus初始化完成!")
        return True

    # ------------------------------------------------------------------ #
    #  CRUD 操作
    # ------------------------------------------------------------------ #

    def check_document_exists(self, doc_path_name: str) -> bool:
        """检查文档是否已存在（按 doc_path_name 去重键查询）"""
        try:
            self._load_collection()
            filter_expr = f'doc_path_name == "{doc_path_name}"'
            results = self.client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=[MilvusDocumentField.ID.value],
                limit=1
            )
            return len(results) > 0
        except Exception as e:
            logger.error(f"检查文档是否存在失败: {e}")
            raise e

    def delete_existing_document(self, doc_path_name: str) -> bool:
        """删除指定文档的所有向量记录（按 doc_path_name）"""
        try:
            if not doc_path_name or not doc_path_name.strip():
                logger.error("错误: 文档路径名不能为空，拒绝执行删除操作")
                return False
            delete_expr = f'doc_path_name == "{doc_path_name}"'
            result = self.client.delete(
                collection_name=self.collection_name,
                filter=delete_expr
            )
            logger.info(f"删除已存在的文档记录: {doc_path_name}")
            return True
        except Exception as e:
            logger.error(f"删除已存在文档失败: {e}")
            raise e

    def insert_document(self, doc_data: MilvusDocument) -> bool:
        """插入文档数据（统一混合 schema）

        sparse_vector 由 BM25 函数自动从 content 生成，插入时不能手动传，
        否则会覆盖/冲突，因此此处主动剥离 sparse_vector，保留 chunk_seq。
        其余字段（含 chunk_seq）正常写入；动态字段开启后未来新增标量也无碍。
        """
        try:
            data = asdict(doc_data)
            # BM25 函数输出字段：禁止手动传入
            data.pop(MilvusDocumentField.SPARSE_VECTOR.value, None)

            self.client.insert(
                collection_name=self.collection_name,
                data=data
            )
            logger.info(f"文档 '{doc_data.doc_name}' 插入成功 (chunk_seq={doc_data.chunk_seq})")
            return True
        except Exception as e:
            logger.error(f"插入文档失败: {e}")
            return False

    def flush_collection(self) -> bool:
        """刷新集合（强制落盘）"""
        try:
            self.client.flush(collection_name=self.collection_name)
            logger.info(f"集合 '{self.collection_name}' 刷新成功")
            return True
        except Exception as e:
            logger.error(f"刷新集合失败: {e}")
            return False

    # ------------------------------------------------------------------ #
    #  检索接口
    # ------------------------------------------------------------------ #

    def search_similar_documents(self, query_vector, limit=10):
        """Dense-only 相似搜索（入库侧辅助用途 / 兼容调试）

        注意：问答侧的混合检索在 mildoc_web/rag_query.py 中独立实现。
        此处为 dense 单路检索，HNSW 使用 ef 参数。
        """
        try:
            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 64}
            }
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                anns_field=MilvusDocumentField.CONTENT_VECTOR.value,
                search_params=search_params,
                limit=limit,
                output_fields=[
                    MilvusDocumentField.DOC_NAME.value,
                    MilvusDocumentField.DOC_PATH_NAME.value,
                    MilvusDocumentField.DOC_TYPE.value,
                    MilvusDocumentField.CONTENT.value,
                    MilvusDocumentField.EMBEDDING_MODEL.value,
                ]
            )
            return results[0] if results else []
        except Exception as e:
            logger.error(f"搜索失败: {e}")
            return []

    def get_collection_info(self):
        """获取集合信息（用于诊断/调试）"""
        try:
            info = self.client.describe_collection(collection_name=self.collection_name)
            return info
        except Exception as e:
            logger.error(f"获取集合信息失败: {e}")
            return None

    @property
    def is_hybrid(self) -> bool:
        """当前集合是否为混合检索 schema（统一后恒为 True）"""
        return True


# ================================================================== #
#  图片集合（多模态检索，方案 B）
#  - 独立集合 mildoc_image_collection：只存图片块
#    （描述文本 + dense_mm 多模态向量 + image_path），文本集合零改动。
#  - 为什么独立集合：Milvus 的向量字段每行必须填值，若在文本集合加
#    dense_mm，文本块也得生成多模态向量（成本翻倍）；独立集合只给
#    图片块算向量，最省，且无需重建文本集合。
#  - 检索：问题文本 → 多模态模型编码 → 在本集合 COSINE 检索 → 命中
#    图片（image_path）返回前端展示。
# ================================================================== #


class MilvusImageAPI:
    """图片集合（多模态检索）管理：创建/索引/插入/检索。"""

    def __init__(self):
        self.database_name = os.getenv("MILVUS_DATABASE")
        self.collection_name = os.getenv("MILVUS_MM_COLLECTION", "mildoc_image_collection")
        self.mm_dim = int(os.getenv("MM_EMBED_DIM", "2048"))
        self.index_name = f"{self.collection_name}_idx"

        if not self.database_name:
            raise ValueError("Milvus 配置错误：缺少 MILVUS_DATABASE")

        # 确保数据库存在（同 MilvusAPI）
        _ensure_database_exists(os.getenv('MILVUS_HOST'), os.getenv('MILVUS_PORT'),
                                os.getenv('MILVUS_USER'), os.getenv('MILVUS_PASSWORD'),
                                self.database_name)

        self.client = MilvusClient(
            uri=f"http://{os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}",
            user=os.getenv('MILVUS_USER'),
            password=os.getenv('MILVUS_PASSWORD'),
            db_name=self.database_name
        )
        self._initialize()

    # ---- Schema ----
    def _build_schema(self):
        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="doc_name", datatype=DataType.VARCHAR, max_length=500)
        schema.add_field(field_name="doc_path_name", datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name="doc_type", datatype=DataType.VARCHAR, max_length=50)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)  # 图片描述文本
        schema.add_field(field_name="image_path", datatype=DataType.VARCHAR, max_length=1000)  # MinIO object path
        schema.add_field(field_name="dense_mm", datatype=DataType.FLOAT_VECTOR, dim=self.mm_dim)  # 多模态向量
        schema.add_field(field_name="embedding_model", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="chunk_seq", datatype=DataType.INT64)  # 关联文本分片序号（图文混排用）
        return schema

    def _initialize(self) -> bool:
        if not self.client.has_collection(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name, schema=self._build_schema())
            logger.info("图片集合 '%s' 创建成功 (dense_mm dim=%d)", self.collection_name, self.mm_dim)
        indexes = self.client.list_indexes(collection_name=self.collection_name)
        if self.index_name not in indexes:
            params = self.client.prepare_index_params()
            params.add_index(field_name="dense_mm", index_type="HNSW",
                             metric_type="COSINE",
                             params={"M": 16, "efConstruction": 200},
                             index_name=self.index_name)
            self.client.create_index(collection_name=self.collection_name, index_params=params)
            logger.info("图片集合索引创建成功: dense_mm/HNSW/COSINE")
        self.client.load_collection(collection_name=self.collection_name)
        logger.info("图片集合加载完成: %s", self.collection_name)
        return True

    # ---- 写入 ----
    def insert_image(self, *, content: str, doc_name: str, doc_path_name: str,
                     doc_type: str, image_path: str, dense_mm: list,
                     embedding_model: str = "qwen3-vl-embedding",
                     chunk_seq: int = 0) -> bool:
        """插入一个图片块：描述文本 + 多模态向量 + 图片路径 + 关联文本分片序号。"""
        try:
            self.client.insert(collection_name=self.collection_name, data={
                "doc_name": doc_name,
                "doc_path_name": doc_path_name,
                "doc_type": doc_type,
                "content": content,
                "image_path": image_path,
                "dense_mm": dense_mm,
                "embedding_model": embedding_model,
                "chunk_seq": chunk_seq,
            })
            logger.info("图片块入库成功: %s", image_path)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("图片块入库失败 %s: %s", image_path, e)
            return False

    def delete_document(self, doc_path_name: str) -> bool:
        """删除某文档的全部图片块（文档更新/删除时联动）。"""
        try:
            if not doc_path_name or not doc_path_name.strip():
                return False
            self.client.delete(collection_name=self.collection_name,
                               filter=f'doc_path_name == "{doc_path_name}"')
            logger.info("已删除图片集合记录: %s", doc_path_name)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("删除图片集合记录失败 %s: %s", doc_path_name, e)
            return False

    def flush_collection(self) -> bool:
        """强制落盘（上传后立即可见）。"""
        try:
            self.client.flush(collection_name=self.collection_name)
            logger.info("图片集合刷新成功")
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("图片集合刷新失败: %s", e)
            return False

    # ---- 检索 ----
    def search_images(self, mm_vector: list, limit: int = 5) -> list:
        """用多模态向量检索图片块（跨模态：文本/图片查询 → 命中图片）。"""
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                data=[mm_vector],
                anns_field="dense_mm",
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=limit,
                output_fields=["image_path", "doc_name", "doc_path_name", "content"],
            )
            hits = results[0] if results else []
            return [{
                "image_path": h.get("entity", {}).get("image_path", ""),
                "doc_name": h.get("entity", {}).get("doc_name", ""),
                "doc_path_name": h.get("entity", {}).get("doc_path_name", ""),
                "content": h.get("entity", {}).get("content", ""),
                "score": h.get("distance"),
            } for h in hits]
        except Exception as e:  # noqa: BLE001
            logger.error("图片集合检索失败: %s", e)
            return []

    def get_collection_info(self):
        try:
            return self.client.describe_collection(collection_name=self.collection_name)
        except Exception as e:  # noqa: BLE001
            logger.error("获取图片集合信息失败: %s", e)
            return None

    def query_by_chunk(self, doc_path_name: str, chunk_seq: int) -> List[dict]:
        """按 文档路径 + 文本分片序号 取该分片关联的所有图片（图文混排用）。

        返回 [{"image_path", "content"}, ...]（与文本分片一一对应，图片出现在该分片文字附近）。
        """
        try:
            self.client.load_collection(collection_name=self.collection_name)
            rows = self.client.query(
                collection_name=self.collection_name,
                filter=f'doc_path_name == "{doc_path_name}" and chunk_seq == {chunk_seq}',
                output_fields=["image_path", "content"],
                limit=20,
            )
            return [{"image_path": r.get("image_path", ""), "content": r.get("content", "")}
                    for r in rows if r.get("image_path")]
        except Exception as e:  # noqa: BLE001
            logger.warning("按分片查询图片失败: %s", e)
            return []


# 使用示例
if __name__ == "__main__":
    milvus_api = MilvusAPI()
    print(f"混合检索 schema: {milvus_api.is_hybrid}")

    info = milvus_api.get_collection_info()
    if info:
        pprint("集合信息:")
        pprint(info)
