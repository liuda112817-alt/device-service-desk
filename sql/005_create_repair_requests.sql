-- 创建报修请求记录表（用于幂等控制）
CREATE TABLE repair_requests (
    -- 提交标识（可以由前端生成，如 UUID 或雪花算法 ID）
    request_id VARCHAR(100) NOT NULL,

    -- 当前员工标识
    reporter_id VARCHAR(50) NOT NULL,

    -- 本次请求的设备编号
    device_id VARCHAR(50) NOT NULL,

    -- 本次请求经过清理后的故障描述
    -- 使用 TRIM 拦截空字符串和纯空格
    fault_description TEXT NOT NULL
        CHECK (TRIM(fault_description) <> ''),
        CHECK (CHAR_LENGTH(TRIM(fault_description)) <= 500),

    -- 本次提交创建的工单编号，外键关联工单表
    ticket_id VARCHAR(50) NOT NULL,

    -- 提交记录创建时间
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- 操作类型（创建/追加）
    operation_type VARCHAR(20) NOT NULL DEFAULT 'create' CHECK (operation_type IN ('create', 'append')),

    -- 关联的故障记录 ID
    fault_id VARCHAR(50) NOT NULL,

    -- 该操作是否真正新增了故障（用于记录当时的真实结果）
    result_added BOOLEAN NOT NULL DEFAULT TRUE,

    CHECK (TRIM(request_id) <> ''),


    -- 组合主键：保证同一员工的同一个提交标识只能记录一次
    PRIMARY KEY (reporter_id, request_id),

    -- 外键约束：保证 ticket_id 必须在工单表中真实存在
    FOREIGN KEY (ticket_id) REFERENCES repair_tickets(ticket_id),

    -- 使用 (ticket_id, fault_id) 组合外键
    -- 作用：强制要求这个 fault_id 必须属于同一个 ticket_id，防止跨工单错乱
    FOREIGN KEY (ticket_id, fault_id) REFERENCES repair_ticket_faults(ticket_id, fault_id)
);
