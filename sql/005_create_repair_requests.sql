CREATE TABLE repair_requests (
    request_id VARCHAR(100) NOT NULL,
    reporter_id VARCHAR(50) NOT NULL,
    device_id VARCHAR(50) NOT NULL,
    fault_description TEXT NOT NULL CHECK (TRIM(fault_description) <> ''),
    ticket_id VARCHAR(50) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    operation_type VARCHAR(20) NOT NULL CHECK (operation_type IN ('create', 'append')),
    fault_id VARCHAR(50) NOT NULL,
    result_added BOOLEAN NOT NULL,
    PRIMARY KEY (reporter_id, request_id),
    FOREIGN KEY (ticket_id) REFERENCES repair_tickets(ticket_id),
    CONSTRAINT repair_requests_request_id_check CHECK (TRIM(request_id) <> ''),
    CONSTRAINT repair_requests_description_length_check CHECK (CHAR_LENGTH(TRIM(fault_description)) <= 500),
    CONSTRAINT repair_requests_ticket_fault_fkey
        FOREIGN KEY (ticket_id, fault_id) REFERENCES repair_ticket_faults(ticket_id, fault_id)
);

