import json
from datetime import datetime
from typing import Dict, Any
import os
from dotenv import load_dotenv

from minio import Minio
from .parsers.object_parser import SimpleObjectParser
from .embedding.text import EmbeddingTool
from .store.milvus import MilvusAPI, MilvusDocument
from .logger.logging import setup_logging

load_dotenv()

logger = setup_logging()


# Minio 配置信息。
MINIO_BUCKET = os.getenv('MINIO_BUCKET')
MINIO_ENDPOINT = os.getenv('MINIO_ENDPOINT')
MINIO_ACCESS_KEY = os.getenv('MINIO_ACCESS_KEY')
MINIO_SECRET_KEY = os.getenv('MINIO_SECRET_KEY')
MINIO_REGION = os.getenv('MINIO_REGION')
MINIO_USE_VIRTUAL_HOST = os.getenv('MINIO_USE_VIRTUAL_HOST', 'false').lower() == 'true'
MINIO_USE_SSL = os.getenv('MINIO_USE_SSL', 'false').lower() == 'true'

## 获取MinIO客户端
def _get_minio_client() -> Minio:
    client = Minio(
        endpoint=MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_USE_SSL,
        region=MINIO_REGION,
    )

    if MINIO_USE_VIRTUAL_HOST:
        client.enable_virtual_style_endpoint()
        
    return client

class MinioEventHandler:
    """Minio事件监听器"""
    
    def __init__(self, bucket_name: str = None):
        """
        初始化监听器
        
        Args:
            bucket_name (str): 要监听的桶名称，默认从环境变量获取
        """
        self.bucket_name = bucket_name or os.getenv("MINIO_BUCKET", "mildoc")
        
        # 初始化各个组件
        self.minio_client = _get_minio_client()

        # 自动确保桶存在（Docker 容器/数据卷重置后桶会丢；用户诉求"不用自己建立"）
        # 不成功只告警不阻塞：后续处理对象时会再次暴露问题
        try:
            if not self.minio_client.bucket_exists(self.bucket_name):
                self.minio_client.make_bucket(self.bucket_name)
                logger.info("MinIO 桶 '%s' 不存在，已自动创建", self.bucket_name)
            else:
                logger.info("MinIO 桶 '%s' 已存在", self.bucket_name)
        except Exception as e:  # noqa: BLE001
            logger.warning("自动创建 MinIO 桶失败（继续初始化，后续可能报 NoSuchBucket）: %s", e)

        # 初始化解析器
        logger.info("初始化解析器...")
        self.parser: SimpleObjectParser = SimpleObjectParser(minio_client=self.minio_client)
        
        # 初始化Milvus
        logger.info("初始化Milvus...")
        self.milvus_api: MilvusAPI = MilvusAPI()
        
        # 测试embedding工具
        logger.info("测试embedding工具...")
        self.embedding_tool: EmbeddingTool = EmbeddingTool()

        # 多模态（方案B，可选）：mm embedding 服务 + 图片集合。
        # mm 服务不可用时不启用，图片仅走描述文本（方案A），静默降级。
        self.mm_client = None
        self.image_api = None
        try:
            from .embedding.mm_client import MMEndpointClient
            from .store.milvus import MilvusImageAPI
            _mm = MMEndpointClient()
            if _mm.health():
                self.mm_client = _mm
                self.image_api = MilvusImageAPI()
                logger.info("多模态服务已启用（图片集合 %s）", self.image_api.collection_name)
            else:
                logger.warning("多模态服务未就绪（%s），图片仅走描述文本（方案A）", _mm.base_url)
        except Exception as e:  # noqa: BLE001
            logger.warning("多模态初始化失败，降级为方案A（不影响文本入库）: %s", e)

        logger.info("所有组件初始化完成！")
    
    def _extract_event_info(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        从事件数据中提取关键信息
        
        Args:
            event_data (Dict[str, Any]): 事件数据
            
        Returns:
            Dict[str, Any]: 提取的信息
        """
        try:

            #logger.info(f"event_data: {event_data}")
            logger.info(f"数据: {json.dumps(event_data, ensure_ascii=False, indent=2)}")

            record = event_data.get('Records', [{}])[0]
            s3_info = record.get('s3', {})
            
            return {
                'event_name': record.get('eventName', ''),
                'event_time': record.get('eventTime', ''),
                'bucket_name': s3_info.get('bucket', {}).get('name', ''),
                'object_name': s3_info.get('object', {}).get('key', ''),
                'object_size': s3_info.get('object', {}).get('size', 0),
                'content_type': s3_info.get('object', {}).get('contentType', ''),
                'etag': s3_info.get('object', {}).get('eTag', ''),
            }
        except Exception as e:
            logger.error(f"提取事件信息失败: {e}")
            return {}
    
    def _handle_object_created(self, event_info: Dict[str, Any]):
        """
        处理对象创建事件
        
        Args:
            event_info (Dict[str, Any]): 事件信息
        """
        try:
            bucket_name = event_info['bucket_name']
            object_name = event_info['object_name']
            
            logger.info(f"\n=== 处理新增对象: {bucket_name}/{object_name} ===")
            logger.info(f"对象大小: {event_info['object_size']} 字节")
            logger.info(f"内容类型: {event_info['content_type']}")
            
            # 直接调用_process_single_object方法处理
            self._process_single_object(bucket_name, object_name, force_update=True)
            
        except Exception as e:
            logger.error(f"处理对象创建事件失败: {e}")
    
    def _handle_object_deleted(self, event_info: Dict[str, Any]):
        """
        处理对象删除事件
        
        Args:
            event_info (Dict[str, Any]): 事件信息
        """
        try:
            bucket_name = event_info['bucket_name']
            object_name = event_info['object_name']
            doc_path_name = object_name  # 不再包含bucket_name前缀
            
            logger.info(f"\n=== 处理删除对象: {bucket_name}/{object_name} ===")
            
            # 从Milvus中删除相关记录
            logger.info("从Milvus中查找并删除相关记录...")
            
            # 使用MilvusAPI的删除方法
            if self.milvus_api.delete_existing_document(doc_path_name):
                logger.info(f"成功删除文档记录: {doc_path_name}")
            else:
                logger.error(f"删除文档记录失败: {doc_path_name}")
            # 多模态：同步删除图片集合记录
            if self.image_api:
                self.image_api.delete_document(doc_path_name)
            
        except Exception as e:
            logger.error(f"处理对象删除事件失败: {e}")
    
    def _process_event(self, event_data: Dict[str, Any]):
        """
        处理单个事件
        
        Args:
            event_data (Dict[str, Any]): 事件数据
        """
        try:
            # 提取事件信息
            event_info = self._extract_event_info(event_data)
            if not event_info:
                logger.error("无法提取事件信息，跳过处理")
                return
            
            event_name = event_info['event_name']
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            logger.info(f"\n[{timestamp}] 收到事件: {event_name}")
            logger.info(f"对象: {event_info['bucket_name']}/{event_info['object_name']}")
            
            # 根据事件类型进行处理
            if 'ObjectCreated' in event_name:
                self._handle_object_created(event_info)
            elif 'ObjectRemoved' in event_name:
                self._handle_object_deleted(event_info)
            else:
                logger.error(f"未处理的事件类型: {event_name}")
                
        except Exception as e:
            logger.error(f"处理事件时出错: {e}")
    
    def _process_single_object(self, bucket_name: str, object_name: str, force_update: bool = False):
        """
        处理单个对象（用于全量刷新和排查补漏）
        
        Args:
            bucket_name (str): 桶名称
            object_name (str): 对象名称
            force_update (bool): 是否强制更新（True=全量刷新，False=排查补漏）
        
        Returns:
            bool: 处理是否成功
        """
        try:
            doc_path_name = object_name  # 不再包含bucket_name前缀

            # 跳过「衍生图片」：hi_res 提取的图区会落盘到 MinIO 的 `mildoc_images/` 前缀
            # （见 parsers/unstructured.py:MINIO_IMAGE_PREFIX），它们是所属 PDF 的 chunk_images
            # 统一入库的，不应作为独立源文档被重复解析。
            # 否则每上传一个 PDF，提取出的 N 张图会再次触发 ObjectCreated → 被 ImageParser 重复解析，
            # 既浪费算力，又把图片描述当成独立文本分片污染 mildoc_collection。
            if object_name.startswith("mildoc_images/"):
                logger.info(f"  跳过衍生图片（由所属 PDF 统一处理，不重复解析）: {object_name}")
                return True

            # 如果是排查补漏模式，先检查是否已存在
            if not force_update:
                if self.milvus_api.check_document_exists(doc_path_name):
                    logger.info(f"  文档已存在，跳过: {object_name}")
                    return True
            
            logger.info(f"  处理文档: {object_name}")
            
            # 解析对象内容
            parse_result = self.parser.parse_object(bucket_name, object_name)
            
            if 'error' in parse_result:
                logger.error(f"    解析失败: {parse_result['error']}")
                return False
            
            if not parse_result['contents'] and not parse_result.get('images'):
                logger.error(f"    未提取到文本内容也非图片，跳过")
                return True
            
            logger.info(f"    解析成功，获得 {len(parse_result['contents'])} 个文本片段")
            
            # 如果是强制更新，先删除已存在的记录
            if force_update:
                self.milvus_api.delete_existing_document(doc_path_name)
                if self.image_api:
                    self.image_api.delete_document(doc_path_name)
            
            # 为每个文本片段生成embedding并存储到Milvus
            success_count = 0
            chunk_images_map = parse_result.get("chunk_images", [])
            for i, content in enumerate(parse_result['contents']):
                try:
                    # 生成embedding向量
                    embedding_vector = self.embedding_tool.get_embedding(content)
                    if not embedding_vector:
                        logger.error(f"    片段 {i+1} embedding生成失败，跳过")
                        continue

                    # 该分片关联图片路径（布局感知，图文混排用）
                    img_paths = []
                    if i < len(chunk_images_map):
                        img_paths = [im.get("image_path", "") for im in chunk_images_map[i]
                                     if im.get("image_path")]

                    # 准备文档数据
                    doc_data = MilvusDocument(
                        doc_name=parse_result['doc_name'],
                        doc_path_name=parse_result['doc_path_name'],
                        doc_type=parse_result['doc_type'],
                        doc_md5=parse_result['doc_md5'],
                        doc_length=parse_result['doc_length'],
                        content=content,
                        content_vector=embedding_vector,
                        embedding_model=self.embedding_tool.model,
                        chunk_seq=i,
                        image_paths=img_paths,
                    )

                    # 存储到Milvus（允许重复，因为我们已经处理了去重逻辑）
                    if self.milvus_api.insert_document(doc_data):
                        success_count += 1
                    else:
                        logger.error(f"    片段 {i+1} 存储失败")
                
                except Exception as e:
                    logger.error(f"    处理片段 {i+1} 时出错: {e}")
                    continue
            
            logger.info(f"    完成！成功存储 {success_count}/{len(parse_result['contents'])} 个片段")

            # 多模态（方案B）：图片对象 → mm 向量入库（图片集合）
            # 失败不阻塞：仅跳过图片向量，描述文本已入文本集合（方案A兜底）
            # 按 chunk_images 逐分片插入，带 chunk_seq 关联，便于检索时图文一起返回
            if chunk_images_map and self.mm_client and self.image_api:
                for ci, cimgs in enumerate(chunk_images_map):
                    for img in cimgs:
                        ipath = img.get("image_path", object_name)
                        try:
                            vec = self.mm_client.embed_image(img["data"])
                            if vec:
                                self.image_api.insert_image(
                                    content=img["content"] or "",  # 描述可为空
                                    doc_name=parse_result["doc_name"],
                                    doc_path_name=parse_result["doc_path_name"],
                                    doc_type=parse_result["doc_type"],
                                    image_path=ipath,
                                    dense_mm=vec,
                                    chunk_seq=ci,
                                )
                            else:
                                logger.warning("    多模态向量为空，跳过图片集合入库: %s", ipath)
                        except Exception as e:  # noqa: BLE001
                            logger.warning("    多模态入库失败（跳过图片向量）: %s", e)

            # 立即 flush，保证上传后马上可见（Milvus 不 flush 的话 row_count/查询看不到新数据）
            try:
                self.milvus_api.flush_collection()
                if self.image_api:
                    self.image_api.flush_collection()
            except Exception as e:  # noqa: BLE001
                logger.warning("    flush 失败（不影响入库，稍后自动落盘）: %s", e)

            return success_count > 0
            
        except Exception as e:
            logger.error(f"  处理对象失败: {e}")
            return False
    
    def full_update(self):
        """
        模式1：全量刷新 - 遍历Minio桶中的所有数据并更新到Milvus
        """
        logger.info(f"\n=== 模式1：全量刷新 ===")
        logger.info(f"正在遍历桶 '{self.bucket_name}' 中的所有对象...")
        
        try:
            # 获取桶中的所有对象
            objects = self.minio_client.list_objects(self.bucket_name, recursive=True)
            
            total_objects = 0
            processed_objects = 0
            
            for obj in objects:
                object_name = obj.object_name
                
                # 跳过文件夹
                if object_name.endswith('/'):
                    continue

                total_objects += 1
                
                logger.info(f"\n[{total_objects}] 处理对象: {object_name}")
                
                if self._process_single_object(self.bucket_name, object_name, force_update=True):
                    processed_objects += 1
                    
            self.milvus_api.flush_collection()
            
            logger.info(f"\n=== 全量刷新完成 ===")
            logger.info(f"总对象数: {total_objects}")
            logger.info(f"成功处理: {processed_objects}")
            logger.info(f"失败数量: {total_objects - processed_objects}")
            
        except Exception as e:
            logger.error(f"全量刷新失败: {e}")
    
    def backfill_update(self):
        """
        模式2：排查补漏 - 检查Milvus中不存在的文档并新增
        """
        logger.info(f"\n=== 模式2：排查补漏 ===")
        logger.info(f"正在检查桶 '{self.bucket_name}' 中缺失的文档...")
        
        try:
            # 获取桶中的所有对象
            objects = self.minio_client.list_objects(self.bucket_name, recursive=True)
            
            total_objects = 0
            new_objects = 0
            existing_objects = 0
            
            for obj in objects:
                object_name = obj.object_name
                
                # 跳过文件夹
                if object_name.endswith('/'):
                    continue
                
                total_objects += 1

                logger.info(f"\n[{total_objects}] 检查对象: {object_name}")
                
                # 检查是否已存在
                if self.milvus_api.check_document_exists(object_name):
                    logger.info(f"  已存在，跳过")
                    existing_objects += 1
                else:
                    logger.info(f"  不存在，开始处理...")
                    if self._process_single_object(self.bucket_name, object_name, force_update=False):
                        new_objects += 1
            
            self.milvus_api.flush_collection()
            
            logger.info(f"\n=== 排查补漏完成 ===")
            logger.info(f"总对象数: {total_objects}")
            logger.info(f"已存在: {existing_objects}")
            logger.info(f"新增: {new_objects}")
            logger.info(f"失败数量: {total_objects - existing_objects - new_objects}")
            
        except Exception as e:
            logger.error(f"排查补漏失败: {e}")
    
    def start_listening(self):
        """
        模式3：增量更新 - 根据消息通知进行增量更新
        """
        logger.info(f"\n=== 模式3：增量更新 ===")
        logger.info(f"开始监听桶 '{self.bucket_name}' 的事件...")
        logger.info("按 Ctrl+C 停止监听")

        # 启动监听前，先把桶中已存在但尚未入库的文档补齐。
        # 原因：listen_bucket_notification 是「增量」监听，只接收启动之后发生的事件，
        # 不会回溯桶内已有的对象；若不先补存量，重置后 / 启动前上传的文档永远不会入库。
        try:
            logger.info("监听前自动执行一次存量补漏（backfill），处理桶中已有但未入库的文档...")
            self.backfill_update()
        except Exception as e:
            logger.error(f"启动前存量补漏异常（不影响后续监听）: {e}")

        try:
            # 监听桶事件
            events = self.minio_client.listen_bucket_notification(
                bucket_name=self.bucket_name,
                events=['s3:ObjectCreated:*', 's3:ObjectRemoved:*']
            )
            
            for event in events:
                try:
                    if event:
                        # 解析事件数据
                        if isinstance(event, bytes):
                            event_data = json.loads(event.decode('utf-8'))
                        elif isinstance(event, str):
                            event_data = json.loads(event)
                        elif isinstance(event, dict):
                            event_data = event
                        else:
                            logger.error(f"未知的事件数据类型: {type(event)}")
                            continue
                        
                        # 处理事件
                        self._process_event(event_data)
                        
                except json.JSONDecodeError as e:
                    logger.error(f"解析事件数据失败: {e}")
                except Exception as e:
                    logger.error(f"处理事件失败: {e}")
                    
        except KeyboardInterrupt:
            logger.info("\n监听已停止")
        except Exception as e:
            logger.error(f"监听过程中出错: {e}")
 