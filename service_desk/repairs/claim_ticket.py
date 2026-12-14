from service_desk.repairs.ticket_operations import read_ticket, ticket_transaction


class TicketAlreadyClaimedError(Exception):
    """工单已离开待接单状态。"""


def claim_ticket(ticket_id: str, current_user_id: str) -> dict:
    """维修员通过带待接单状态条件的更新认领工单。"""
    with ticket_transaction() as (conn, cursor):
        cursor.execute(
            """
            UPDATE repair_tickets
            SET status = 'in_progress', assignee_id = %s
            WHERE ticket_id = %s AND status = 'pending'
            RETURNING ticket_id, status, assignee_id, reporter_id, device_id, fault_description
            """,
            (current_user_id, ticket_id),
        )
        ticket = cursor.fetchone()
        if ticket is None:
            # 工单不存在时 read_ticket 抛出 TicketNotFoundError。
            read_ticket(cursor, ticket_id)
            raise TicketAlreadyClaimedError("仅待接单的工单可以接单。")

        conn.commit()
        return ticket
