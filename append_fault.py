import uuid
from psycopg2 import errors
from ticket_operations import (
    TicketClosedError, clean_text, ticket_transaction, find_request,
    check_request, read_ticket, check_ticket_owner, save_request, append_result,
)


def append_ticket_fault(ticket_id, fault_description, current_user_id, request_id):
    ticket_id = clean_text(ticket_id, "工单编号", 50)
    description = clean_text(fault_description, "故障描述", 500)
    request_id = clean_text(request_id, "提交标识", 100)

    with ticket_transaction() as (conn, cursor):
        try:
            saved = find_request(cursor, current_user_id, request_id)
            if saved:
                check_request(saved, "append", description, ticket_id=ticket_id)
                return append_result(cursor, saved)

            # for_update=True 会在底层生成 SQL: SELECT ... FOR UPDATE
            # 这会给这张工单加上行级排他锁，防止其他并发请求同时修改这张工单（比如同时修改状态或追加）。
            ticket = read_ticket(cursor, ticket_id, for_update=True)

            # 等待工单锁期间，另一个请求可能已完成；先重查，再判断关闭状态。
            # 为什么要重新查一次？假设请求 A 和 B 同时到达，都通过了阶段 1（没查到记录）。
            # A 抢先一步拿到了锁，完成了操作并提交。B 在这里等待锁释放。
            # 等 B 拿到锁时，A 已经执行完了。所以 B 必须重新查一次，看看 A 是不是已经办妥了。
            saved = find_request(cursor, current_user_id, request_id)
            if saved:
                check_request(saved, "append", description, ticket_id=ticket_id)
                return append_result(cursor, saved)

            check_ticket_owner(ticket, current_user_id)

            if ticket["status"] != "pending":
                raise TicketClosedError("工单已关闭，不能继续补充故障")

            # 使用 ON CONFLICT DO NOTHING：如果这条工单下已经有完全相同的描述（利用了 TRIM 索引），就不插
            # 如果插入成功，RETURNING fault_id 会返回新生成的 ID；
            # 如果因为冲突没插入，RETURNING 返回空，fetchone() 就是 None。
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
            # 如果 fault 是 None，说明冲突了（这个现象之前已经记录过了）。
            # 那么我们需要把那个已经存在的 fault_id 查出来复用。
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


def get_ticket_faults(ticket_id, current_user_id):
    ticket_id = clean_text(ticket_id, "工单编号", 50)
    with ticket_transaction() as (_, cursor):
        ticket = read_ticket(cursor, ticket_id)
        check_ticket_owner(ticket, current_user_id)
        cursor.execute(
            """
            SELECT fault_id, ticket_id, reporter_id, fault_description, created_at
            FROM repair_ticket_faults
            WHERE ticket_id = %s ORDER BY created_at, fault_id
            """,
            (ticket_id,),
        )
        return cursor.fetchall()
