-- MilDoc 用户与聊天记忆层 schema
-- 数据库由 docker-compose 的 MYSQL_DATABASE=mildoc_auth 自动创建，
-- 此处只负责建表（幂等）。

USE mildoc_auth;

-- 客户用户表（与管理员账号体系分开）
CREATE TABLE IF NOT EXISTS customers (
  id             BIGINT AUTO_INCREMENT PRIMARY KEY,
  username       VARCHAR(64)  NOT NULL,
  password_hash  VARCHAR(255) NOT NULL,
  nickname       VARCHAR(64)  DEFAULT NULL,
  email          VARCHAR(128) DEFAULT NULL,
  status         TINYINT       NOT NULL DEFAULT 1 COMMENT '1=正常 0=禁用',
  created_at     DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login_at  DATETIME      DEFAULT NULL,
  UNIQUE KEY uk_username (username),
  UNIQUE KEY uk_email (email),
  KEY idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 会话表（每个客户可有多段对话）
CREATE TABLE IF NOT EXISTS conversations (
  id          BIGINT AUTO_INCREMENT PRIMARY KEY,
  customer_id BIGINT        NOT NULL,
  title       VARCHAR(255)  DEFAULT NULL,
  created_at  DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at  DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  KEY idx_customer (customer_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 消息表（客户问题与 agent 回答）
-- customer_id 冗余存储，便于按用户隔离查询，不依赖 JOIN
CREATE TABLE IF NOT EXISTS messages (
  id              BIGINT AUTO_INCREMENT PRIMARY KEY,
  conversation_id BIGINT       NOT NULL,
  customer_id     BIGINT       NOT NULL,
  role            VARCHAR(16)  NOT NULL COMMENT 'user | assistant',
  content         MEDIUMTEXT   NOT NULL,
  sources         MEDIUMTEXT   DEFAULT NULL COMMENT 'JSON 数组：检索来源',
  image_map       MEDIUMTEXT   DEFAULT NULL COMMENT 'JSON: {N:{image_path,content}}，[图N] 渲染映射（答案正文内联图片）',
  created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_customer_conv (customer_id, conversation_id),
  KEY idx_conv (conversation_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 兼容老库（init.sql 只对新部署生效；已存在的库需手工 ALTER TABLE）：
-- ALTER TABLE messages ADD COLUMN image_map MEDIUMTEXT DEFAULT NULL COMMENT 'JSON: {N:{image_path,content}}' AFTER sources;
