-- 1. 创建员工编号序列，空库从 1 开始
CREATE SEQUENCE IF NOT EXISTS user_id_seq START WITH 1 INCREMENT BY 1;

-- 2. 员工编号至少保留三位数字，超过三位时保留完整编号
CREATE OR REPLACE FUNCTION generate_user_id() RETURNS VARCHAR AS $$
DECLARE
    number_text TEXT := nextval('user_id_seq')::TEXT;
BEGIN
    RETURN 'U' || LPAD(number_text, GREATEST(3, LENGTH(number_text)), '0');
END;
$$ LANGUAGE plpgsql;

-- 3. 创建邀请表
CREATE TABLE IF NOT EXISTS user_invitations (
    -- 邀请记录主键
    invitation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- 邀请码的 SHA-256 摘要，数据库不存明文
    token_hash VARCHAR(64) UNIQUE NOT NULL,

    -- 提前锁定的员工编号（如 U003）
    user_id VARCHAR(50) NOT NULL UNIQUE,

    -- 登录账号
    username VARCHAR(50) NOT NULL UNIQUE,

    -- 预分配的角色，只能是指定值
    role VARCHAR(20) NOT NULL CHECK (role IN ('employee', 'dispatcher', 'technician')),

    -- 邀请过期时间（比如 7 天后失效）
    expires_at TIMESTAMPTZ NOT NULL,

    -- 激活时间（为 NULL 表示尚未激活，有值表示已被消费）
    used_at TIMESTAMPTZ,

    -- 邀请创建时间
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. 开始发邀请前，将序列推进到已有员工和已预留编号之后
DO $$
DECLARE
    -- 已有员工和邀请中的最大编号数字
    highest_reserved BIGINT;

    -- 当前序列的 last_value
    sequence_last BIGINT;

    -- 序列是否已经被调用过（nextval 过）
    sequence_called BOOLEAN;
BEGIN
    -- 寻找历史最高编号
    SELECT MAX(SUBSTRING(user_id FROM 2)::BIGINT)
    INTO highest_reserved
    FROM (
        SELECT user_id FROM users
        -- 把 users（已开户）和 user_invitations（已发邀请）两张表的数据合并起来
        UNION ALL
        SELECT user_id FROM user_invitations
    ) AS reserved
    -- 正则表达式过滤。只处理形如 U 开头加纯数字的记录，防止有脏数据导致后面的类型转换报错。
    WHERE user_id ~ '^U[0-9]+$';

    -- 读取当前序列的状态
    SELECT last_value, is_called
    INTO sequence_last, sequence_called
    FROM user_id_seq;

    -- 第一种情况 highest_reserved > sequence_last ：如果你的库里已经有 U005，但序列才走到 3，必须把序列推到 5。
    -- 第二种情况 highest_reserved = sequence_last AND NOT sequence_called：如果库里最大是 U003，序列值也是 3，且还没被调用过。
    -- 如果我们不推进，下一次 nextval 就会返回 3（造成冲突）。所以必须推进。
    IF highest_reserved > sequence_last
        OR (highest_reserved = sequence_last AND NOT sequence_called) THEN
        PERFORM setval('user_id_seq', highest_reserved, TRUE);
    END IF;
END;
$$;
