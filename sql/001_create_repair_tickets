-- 创建工单表
CREATE TABLE repair_tickets (
    -- 1. 工单编号：作为主键（PRIMARY KEY）。
    -- 主键自带两个隐藏属性：不能为空（NOT NULL）且全表唯一（UNIQUE）。
    -- 用 VARCHAR(50)，表示最大 50 个字符的字符串。
    ticket_id VARCHAR(50) PRIMARY KEY,

    -- 2. 提交人标识：记录谁提交的，不能为空。
    reporter_id VARCHAR(50) NOT NULL,

    -- 3. 设备编号：记录是哪台设备，不能为空。
    -- 注意：这里没有加 UNIQUE，因为同一台设备可以有多张历史工单。
    device_id VARCHAR(50) NOT NULL,

    -- 4. 故障描述：记录报修现象，用 TEXT 类型（不限长度的字符串），不能为空。
    -- 这里除了 NOT NULL，我们加一个 CHECK 约束
    -- TRIM() 会把字符串前后的空格全部切掉，如果切完长度还是 0，说明全是空格或空字符串
    fault_description TEXT NOT NULL CHECK (TRIM(fault_description) <> ''),

    -- 5. 工单状态：
    -- NOT NULL：不能为空
    -- DEFAULT 'pending'：新插入数据时如果没写状态，默认填 pending
    -- CHECK (status IN ('pending', 'closed'))：数据库层的检查约束，只能填这两个值
    status VARCHAR(20) NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'closed')),

    -- 6. 创建时间：
    -- TIMESTAMPTZ：带时区的时间戳
    -- NOT NULL：不能为空
    -- DEFAULT CURRENT_TIMESTAMP：默认使用数据库当前时间
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);