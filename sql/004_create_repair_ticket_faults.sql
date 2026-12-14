-- 创建工单故障记录表（一对多）
CREATE TABLE repair_ticket_faults (
    -- 故障记录编号，主键
    fault_id VARCHAR(50) PRIMARY KEY,

    -- 所属工单，外键关联
    ticket_id VARCHAR(50) NOT NULL,

    -- 记录这条现象的员工（来自认证结果）
    reporter_id VARCHAR(50) NOT NULL,

    -- 故障描述，不能为空或全空格
    fault_description TEXT NOT NULL CHECK (TRIM(fault_description) <> ''),

    -- 记录时间
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- 外键约束
    FOREIGN KEY (ticket_id) REFERENCES repair_tickets(ticket_id),

    -- (ticket_id, fault_id) 联合唯一约束
    -- 作用：允许其他表（如 repair_requests）通过 (ticket_id, fault_id) 组合进行外键引用，确保严谨
    UNIQUE (ticket_id, fault_id)
);

-- 故障描述最多 500 字符的检查
ALTER TABLE repair_ticket_faults
ADD CONSTRAINT repair_ticket_faults_description_length_check
CHECK (CHAR_LENGTH(TRIM(fault_description)) <= 500);

-- 同一工单下，故障描述去重（解决 ON CONFLICT 42P10 报错）
-- 注意：这里的表达式必须和代码里 ON CONFLICT 的表达式完全一致
CREATE UNIQUE INDEX repair_ticket_faults_ticket_description_unique
ON repair_ticket_faults (
    ticket_id,
    (TRIM(fault_description))
);