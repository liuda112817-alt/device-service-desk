-- 创建设备表
CREATE TABLE devices(
    -- 设备编号：主键，不能为空且唯一
    device_id VARCHAR(50) PRIMARY KEY,

    -- 设备名称：不能为空
    device_name VARCHAR(100) NOT NULL,

    -- 当前登记使用员工标识：记录这台设备目前归谁用，不能为空
    user_id VARCHAR(50) NOT NULL
);
