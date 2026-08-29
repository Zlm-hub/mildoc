# mildoc_milvus · Milvus 编排

## 职责
提供 Milvus standalone 的 Docker Compose 编排，三种变体按部署环境选择。

## 变体
| 目录 | 用途 | 端口 | 存储 |
|---|---|---|---|
| `milvus_local` | 本机 Windows 开发 | Milvus 19531 / MinIO 19000,19001 / etcd | 自带 MinIO（`mildoc` 桶） |
| `milvus_minio` | 线上服务器（接外部 MinIO） | 19530 / 9091 | 外部 MinIO |
| `milvus_oss` | 线上服务器（接阿里云 OSS） | 19530 / 9091 | 阿里云 OSS |

## 启动
```bash
# 本机
cd mildoc_milvus/milvus_local && docker compose up -d
# 服务器（按存储选一个）
cd mildoc_milvus/milvus_minio && docker compose up -d
# 或 cd mildoc_milvus/milvus_oss && docker compose up -d
```

## 说明
- `milvus_minio` / `milvus_oss` 只起 etcd + Milvus standalone，MinIO/OSS 由运维另行提供。
- 代码只建集合、不建库；库 `mildoc` 丢失需手动 `MilvusClient(...).create_database('mildoc')`。
- 向量维度 768（与 `qwen3.7-text-embedding` 对齐）。
- 可选 Attu 可视化：独立容器，执行 `mildoc_milvus/run_attu`（或 `docker run -d --rm -p 8000:3000 --name attu26 zilliz/attu:v2.6`），不在本 compose 内。
