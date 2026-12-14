import uuid
from psycopg2 import errors
from service_desk.auth import get_user_role
from service_desk.repairs.ticket_operations import (
    TicketClosedError, TicketOwnershipError, clean_text, ticket_transaction, find_request,
    check_request, read_ticket, check_ticket_owner, save_request, append_result,
)

def append_ticket_fault(ticket_id, fault_description, current_user_id, request_id):
    ticket_id = clean_text(ticket_id, "工单编号", 50)
    description = clean_text(fault_description, "故障描述", 500)
    request_id = clean_text(request_id, "提交标识", 100)

    with ticket_transaction() as (conn, cursor):
        try:
            # 同一个提交标识已有回执时，核对内容后直接返回。工单状态只限制新的故障写入。
            saved = find_request(cursor, current_user_id, request_id)
            if saved:
                check_request(saved, "append", description, ticket_id=ticket_id)
                return append_result(cursor, saved)

            # 预览只是查询。写入时用 SELECT ... FOR UPDATE 锁定工单，和接单、关单等状态更新串行。
            ticket = read_ticket(cursor, ticket_id, for_update=True)

            # 如果 A 和 B 起初都没找到提交记录，先拿锁的 A 可能在 B 等锁时完成提交。
            # B 拿锁后要再查一次。同键重试直接取回原结果，新请求再检查工单是否仍待接单。
            saved = find_request(cursor, current_user_id, request_id)
            if saved:
                check_request(saved, "append", description, ticket_id=ticket_id)
                return append_result(cursor, saved)

            check_ticket_owner(ticket, current_user_id)

            if ticket["status"] == "closed":
                raise TicketClosedError("工单已关闭，不能继续补充故障")
            if ticket["status"] != "pending":
                raise TicketClosedError("只有待接单的工单可以补充故障")

            # TRIM 唯一索引对同一工单的故障描述去重。插入成功会返回新 fault_id。
            # 命中重复描述时，ON CONFLICT DO NOTHING 不返回行，下面会查询并复用已有编号。
            cursor.execute(
                """
                INSERT INTO repair_ticket_faults (fault_id, ticket_id, reporter_id, fault_description)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (ticket_id, (TRIM(fault_description))) DO NOTHING
                RETURNING fault_id
                """,
                (str(uuid.uuid4()), ticket_id, current_user_id, description),
            )
            fault = cursor.fetchone()
            added = fault is not None
            if fault is None:
                cursor.execute(
                    """
                    SELECT fault_id FROM repair_ticket_faults
                    WHERE ticket_id = %s AND TRIM(fault_description) = %s
                    """,
                    (ticket_id, description),
                )
                fault = cursor.fetchone()
                if fault is None:
                    raise RuntimeError("重复故障对应的记录缺失")

            saved = {
                "ticket_id": ticket_id, "fault_id": fault["fault_id"],
                "fault_description": description, "result_added": added,
            }
            save_request(
                cursor, request_id=request_id, reporter_id=current_user_id,
                device_id=ticket["device_id"], description=description, ticket_id=ticket_id,
                operation_type="append", fault_id=fault["fault_id"], added=added,
            )
            result = append_result(cursor, saved)
            conn.commit()
            return result
        except errors.UniqueViolation:
            conn.rollback()
            # 同一标识并发用于不同工单时，由提交记录主键决出唯一结果。
            saved = find_request(cursor, current_user_id, request_id)
            if saved:
                check_request(saved, "append", description, ticket_id=ticket_id)
                return append_result(cursor, saved)
            raise


def get_ticket_faults(ticket_id: str, current_user_id: str) -> list[dict]:
    """报修人、接单人及待接单时的维修员可查看完整故障列表。"""
    ticket_id = clean_text(ticket_id, "工单编号", 50)
    with ticket_transaction() as (_, cursor):
        ticket = read_ticket(cursor, ticket_id)
        if ticket["reporter_id"] != current_user_id:
            if get_user_role(current_user_id) != "technician":
                raise TicketOwnershipError("无权查看非本人提交的工单")
            if ticket["status"] != "pending" and ticket["assignee_id"] != current_user_id:
                raise TicketOwnershipError("无权查看该工单的故障")

        cursor.execute(
            """
            SELECT fault_id, ticket_id, reporter_id, fault_description, created_at
            FROM repair_ticket_faults
            WHERE ticket_id = %s ORDER BY created_at, fault_id
            """,
            (ticket_id,),
        )
        return cursor.fetchall()
