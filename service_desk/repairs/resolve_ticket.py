from service_desk.repairs.ticket_operations import (
    TicketOwnershipError,
    clean_text,
    read_ticket,
    ticket_transaction,
)


class TicketResolveError(Exception):
    """工单的当前状态不允许提交维修结果。"""


def resolve_ticket(ticket_id: str, resolution: str, current_user_id: str) -> dict:
    """接单的维修员提交维修结果并将工单送交验收。"""
    resolution = clean_text(resolution, "维修结果", 1000)
    with ticket_transaction() as (conn, cursor):
        cursor.execute(
            """
            UPDATE repair_tickets
            SET status = 'awaiting_acceptance', resolution = %s
            WHERE ticket_id = %s
              AND assignee_id = %s
              AND status = 'in_progress'
            RETURNING ticket_id, status, assignee_id, reporter_id, device_id, fault_description, resolution
            """,
            (resolution, ticket_id, current_user_id),
        )
        ticket = cursor.fetchone()
        if ticket is None:
            current = read_ticket(cursor, ticket_id)
            if current["assignee_id"] not in (None, current_user_id):
                raise TicketOwnershipError("只有接单的维修员可以提交这张工单的维修结果。")
            raise TicketResolveError("工单须由当前维修员接单且处于处理中，才能提交维修结果。")

        conn.commit()
        return ticket
