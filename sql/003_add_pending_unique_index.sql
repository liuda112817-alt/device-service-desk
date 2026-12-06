CREATE UNIQUE INDEX repair_tickets_one_pending_per_device
ON repair_tickets (device_id)
WHERE status = 'pending';
