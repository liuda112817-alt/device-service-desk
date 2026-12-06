CREATE TABLE repair_tickets (
    ticket_id VARCHAR(50) PRIMARY KEY,
    reporter_id VARCHAR(50) NOT NULL,
    device_id VARCHAR(50) NOT NULL,
    fault_description TEXT NOT NULL CHECK (TRIM(fault_description) <> ''),
    status VARCHAR(20) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'closed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);