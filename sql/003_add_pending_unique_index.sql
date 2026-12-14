-- 为待处理工单创建部分唯一索引
-- 保证同一设备最多只有一张未关闭（pending）的工单
CREATE UNIQUE INDEX repair_tickets_one_pending_per_device
ON repair_tickets (device_id)
WHERE status = 'pending';