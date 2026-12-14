-- 1. 扩展工单状态约束
-- 先删除旧的约束（只允许 pending 和 closed）
ALTER TABLE repair_tickets DROP CONSTRAINT IF EXISTS repair_tickets_status_check;
-- 增加新的约束（支持四个状态）
ALTER TABLE repair_tickets ADD CONSTRAINT repair_tickets_status_check
    CHECK (status IN ('pending', 'in_progress', 'awaiting_acceptance', 'closed'));

-- 2. 新增处理人、维修结果、退回原因字段
-- assignee_id 关联 users 表，允许为空（兼容历史没有处理人的旧数据）
ALTER TABLE repair_tickets
    ADD COLUMN assignee_id VARCHAR(50) REFERENCES users(user_id),
    ADD COLUMN resolution TEXT,
    ADD COLUMN reject_reason TEXT;

-- 3. 替换防重复建单的唯一索引
-- 删除旧索引（只限制 pending）
DROP INDEX IF EXISTS repair_tickets_one_pending_per_device;

-- 创建新索引（限制所有未关闭的工单，即 pending, in_progress, awaiting_acceptance）
CREATE UNIQUE INDEX repair_tickets_one_open_per_device
ON repair_tickets (device_id)
WHERE status != 'closed';
