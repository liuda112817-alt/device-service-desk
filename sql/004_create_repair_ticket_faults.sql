CREATE TABLE repair_ticket_faults (
    fault_id VARCHAR(50) PRIMARY KEY,
    ticket_id VARCHAR(50) NOT NULL,
    reporter_id VARCHAR(50) NOT NULL,
    fault_description TEXT NOT NULL CHECK (TRIM(fault_description) <> ''),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (ticket_id) REFERENCES repair_tickets(ticket_id),
    CONSTRAINT repair_ticket_faults_ticket_fault_unique UNIQUE (ticket_id, fault_id)
);

ALTER TABLE repair_ticket_faults
ADD CONSTRAINT repair_ticket_faults_description_length_check
CHECK (CHAR_LENGTH(TRIM(fault_description)) <= 500);

CREATE UNIQUE INDEX repair_ticket_faults_ticket_description_unique
ON repair_ticket_faults (
    ticket_id,
    (TRIM(fault_description))
);
