@echo off
chcp 65001 >nul
REM ============================================================
REM MilDoc 文档索引服务启动（Windows）
REM 监听 MinIO 桶事件，自动解析/向量化入库
REM 注意：main.py 使用相对导入，必须从「项目根」以模块方式启动！
REM       绝对不能在 mildoc_index 目录内运行。
REM 前置：Docker 中间件已启动（MinIO 19000/19001, Milvus 19531）
REM       Milvus 中已存在 mildoc 数据库（容器重置后需先建库）
REM ============================================================

REM 关键：先切到项目根目录（mildoc_202601），否则找不到 mildoc_index 包
REM 用 %~dp0.. 定位根目录（本脚本位于 mildoc_index/ 下），项目挪位置也不用改
cd /d "%~dp0.."

echo [INFO] 当前目录: %CD%
echo [INFO] 启动索引服务（监听 MinIO 事件）...
echo.

uv run python -m mildoc_index.main --provider minio --mode listen

pause
