@echo off
REM 启动 Attu (Milvus 可视化) - 独立容器，需先起 Milvus 栈且 healthy
REM 用法：双击本文件，或在 cmd 里执行 bash 之外直接运行
REM 若 attu26 已存在但已退出，先 docker start 复用；否则重建
docker start attu26 2>nul || (
  docker rm -f attu26 2>nul
  docker run -d --rm -p 8000:3000 --name attu26 zilliz/attu:v2.6
)
echo Attu 已启动，浏览器访问 http://127.0.0.1:8000
echo Milvus 地址填 127.0.0.1:19531，账号 root / 密码 admin123
pause
