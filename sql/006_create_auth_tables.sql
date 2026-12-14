-- 1. 创建用户表
CREATE TABLE IF NOT EXISTS users (
    -- 业务主键，与业务表（设备、工单）关联。
    user_id VARCHAR(50) PRIMARY KEY,

    -- 登录账号
    username VARCHAR(50) UNIQUE NOT NULL,

    -- 登录密码，绝对不要存明文密码。存 Argon2id 算出来的哈希值。
    password_hash VARCHAR(255) NOT NULL,

    -- 角色,（如 employee 员工、dispatcher IT 值班员、technician 维修员），用于后续权限控制。
    role VARCHAR(20) NOT NULL DEFAULT 'employee'
        CHECK (role IN ('employee', 'dispatcher', 'technician')),

    -- 创建时间
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. 创建会话表
CREATE TABLE IF NOT EXISTS user_sessions (
    -- 使用 SQL 标准的自增 ID 规范
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- Token 的摘要，唯一约束自带索引，认证查询极快
    token_hash VARCHAR(64) UNIQUE NOT NULL,

    -- 必须有明确归属，外键约束保证用户存在，级联删除方便清理
    user_id VARCHAR(50) NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,

    -- 会话过期时间
    expires_at TIMESTAMPTZ NOT NULL,

    -- 是否已退出登录（退出登录时改为 TRUE）
    is_revoked BOOLEAN NOT NULL DEFAULT FALSE,

    -- 登录时间
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
