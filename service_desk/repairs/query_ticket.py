import os
import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from service_desk.paths import ENV_FILE
from service_desk.repairs.ticket_operations import TicketNotFoundError, TicketOwnershipError

load_dotenv(ENV_FILE)

def get_ticket(ticket_id):
    """
    根据工单编号查询工单信息。
    找到时返回工单详情，没找到时返回 None。
    数据库异常直接抛出，由调用方处理。
    """
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("未在 .env 文件中找到 DATABASE_URL 配置")

    conn = None
    cursor = None
    try:
        conn = psycopg2.connect(db_url)
        # 使用 RealDictCursor，fetchone() 直接返回字典，而不是元组
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        sql = """
            SELECT ticket_id, reporter_id, device_id, fault_description, status, created_at, resolution, reject_reason
            FROM repair_tickets
            WHERE ticket_id = %s
        """
        cursor.execute(sql, (ticket_id,))

        # fetchone() 按主键精确查询（如查 T001）,没数据时返回 None
        row = cursor.fetchone()
        return row
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()

def get_ticket_for_user(ticket_id, current_user_id):
    """查询工单，包含找不到和越权校验"""
    ticket_data = get_ticket(ticket_id)

    if ticket_data is None:
        raise TicketNotFoundError(f"工单 {ticket_id} 不存在")

    if ticket_data["reporter_id"] != current_user_id:
        raise TicketOwnershipError("无权查看非本人提交的工单")

    return ticket_data

def get_pending_tickets() -> list[dict]:
    """
    获取待接单队列（摘要信息）。
    排序规则：创建时间从早到晚，同一时间按 ticket_id 排序。
    """
    db_url = os.getenv("DATABASE_URL")
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT
                    ticket_id,
                    device_id,
                    fault_description,
                    status,
                    created_at
                FROM repair_tickets
                WHERE status = 'pending'
                ORDER BY created_at ASC, ticket_id ASC
                """
            )
            return cursor.fetchall()
    finally:
        conn.close()

def get_assigned_tickets(technician_id: str) -> list[dict]:
    """
    获取维修员已接的待处理工单（处理中）。
    包含被退回的返工单，并附带退回原因。
    """
    db_url = os.getenv("DATABASE_URL")
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT
                    ticket_id,
                    device_id,
                    fault_description,
                    status,
                    reject_reason,
                    created_at
                FROM repair_tickets
                WHERE assignee_id = %s
                  AND status = 'in_progress'
                ORDER BY created_at ASC, ticket_id ASC
                """,
                (technician_id,)
            )
            return cursor.fetchall()
    finally:
        conn.close()

def get_my_tickets(reporter_id: str) -> list[dict]:
    """
    获取当前报修人提交的所有工单（包含全部状态）。
    按创建时间倒序排列，方便查看最新进度。
    """
    db_url = os.getenv("DATABASE_URL")
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT
                    ticket_id,
                    device_id,
                    fault_description,
                    status,
                    assignee_id,
                    resolution,
                    reject_reason,
                    created_at
                FROM repair_tickets
                WHERE reporter_id = %s
                ORDER BY created_at DESC, ticket_id DESC
                """,
                (reporter_id,)
            )
            return cursor.fetchall()
    finally:
        conn.close()
