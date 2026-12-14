from service_desk.repairs.ticket_operations import (
    check_ticket_owner,
    clean_text,
    read_ticket,
    ticket_transaction,
)


class TicketAcceptError(Exception):
    """工单当前状态不允许验收。"""


def _read_acceptance_update(cursor, ticket_id: str, current_user_id: str) -> dict:
    ticket = cursor.fetchone()
    if ticket is not None:
        return ticket

    current = read_ticket(cursor, ticket_id)
    check_ticket_owner(current, current_user_id)
    raise TicketAcceptError("仅待验收的工单可以通过或退回。")


def accept_ticket(ticket_id: str, current_user_id: str) -> dict:
    """报修人通过验收，关闭工单。"""
    with ticket_transaction() as (conn, cursor):
        cursor.execute(
            """
            UPDATE repair_tickets
            SET status = 'closed'
            WHERE ticket_id = %s
              AND reporter_id = %s
              AND status = 'awaiting_acceptance'
            RETURNING ticket_id, status, reporter_id, assignee_id
            """,
            (ticket_id, current_user_id),
        )
        ticket = _read_acceptance_update(cursor, ticket_id, current_user_id)
        conn.commit()
        return ticket


def reject_ticket(ticket_id: str, reject_reason: str, current_user_id: str) -> dict:
    """报修人提交退回原因，交回原维修员重新处理。"""
    reject_reason = clean_text(reject_reason, "退回原因", 500)
    with ticket_transaction() as (conn, cursor):
        cursor.execute(
            """
            UPDATE repair_tickets
            SET status = 'in_progress', reject_reason = %s
            WHERE ticket_id = %s
              AND reporter_id = %s
              AND status = 'awaiting_acceptance'
            RETURNING ticket_id, status, reporter_id, assignee_id, reject_reason
            """,
            (reject_reason, ticket_id, current_user_id),
        )
        ticket = _read_acceptance_update(cursor, ticket_id, current_user_id)
        conn.commit()
        return ticket
