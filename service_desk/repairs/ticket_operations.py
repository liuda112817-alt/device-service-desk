import os
from contextlib import contextmanager

import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor

from service_desk.paths import ENV_FILE

load_dotenv(ENV_FILE)


class TicketInputError(ValueError):
    """客户端提供的业务参数不合法。"""


class RequestConflictError(Exception):
    """同一提交标识被用于不同操作或不同内容。"""


class TicketNotFoundError(LookupError):
    """工单不存在。"""


class TicketOwnershipError(PermissionError):
    """工单不属于当前员工。"""


class TicketClosedError(Exception):
    """工单已离开待接单状态，无法接受新的补充故障。"""


def clean_text(value, name, max_length):
    if not isinstance(value, str) or not value.strip():
        raise TicketInputError(f"{name}不能为空或全为空白")
    cleaned = value.strip()
    if len(cleaned) > max_length:
        raise TicketInputError(f"{name}清理后最多为 {max_length} 个字符")
    return cleaned


@contextmanager
def ticket_transaction():
    """调用方在完成所有写入后 commit；出错则回滚并继续抛出。"""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("未在 .env 文件中找到 DATABASE_URL 配置")
    conn = None
    cursor = None
    try:
        conn = psycopg2.connect(db_url, connect_timeout=5)
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        yield conn, cursor
    except Exception:
        if conn is not None:
            try:
                conn.rollback()
            except psycopg2.Error:
                # 断连时回滚也可能失败，保留最初的异常供 API 分类处理。
                pass
        raise
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()


def find_request(cursor, reporter_id, request_id):
    cursor.execute(
        """
        SELECT operation_type, device_id, fault_description,
               ticket_id, fault_id, result_added
        FROM repair_requests
        WHERE reporter_id = %s AND request_id = %s
        """,
        (reporter_id, request_id),
    )
    return cursor.fetchone()


def check_request(saved, operation_type, description, *, device_id=None, ticket_id=None):
    """
    校验本次重试的请求内容，是否与数据库中保存的历史记录完全一致。
    如果不一致，抛出冲突异常，防止同一个提交标识被滥用于不同操作。
    """
    # 操作类型和故障描述必须完全一致
    # 任何重试，只要操作变了（比如 create 变 append），或者描述变了，都不算同一次提交
    same = saved["operation_type"] == operation_type and saved["fault_description"] == description
    if operation_type == "create":
        # 如果是创建工单：必须保证设备和历史记录一致
        # 防止同一个 request_id 被用来给不同设备创建工单
        same = same and saved["device_id"] == device_id
    else:
        # 如果是补充故障：必须保证工单号和历史记录一致
        # 防止同一个 request_id 被用来给不同工单追加描述
        # 这里不需要比较 device_id，因为设备是从 ticket_id 派生出来的
        same = same and saved["ticket_id"] == ticket_id
    if not same:
        raise RequestConflictError("相同的提交标识，但操作类型、目标或故障描述与原记录不一致")


def read_ticket(cursor, ticket_id, *, for_update=False):
    statement = """
        SELECT ticket_id, reporter_id, device_id, fault_description, status, created_at, assignee_id
        FROM repair_tickets 
        WHERE ticket_id = %s
    """
    if for_update:
        statement += " FOR UPDATE"
    cursor.execute(statement, (ticket_id,))
    ticket = cursor.fetchone()
    if ticket is None:
        raise TicketNotFoundError(f"工单 {ticket_id} 不存在")
    return ticket


def check_ticket_owner(ticket, current_user_id):
    if ticket["reporter_id"] != current_user_id:
        raise TicketOwnershipError("无权操作非本人提交的工单")


def save_request(cursor, *, request_id, reporter_id, device_id, description,
                 ticket_id, operation_type, fault_id, added):
    cursor.execute(
        """
        INSERT INTO repair_requests (
            request_id, reporter_id, device_id, fault_description,
            ticket_id, operation_type, fault_id, result_added
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (request_id, reporter_id, device_id, description,
         ticket_id, operation_type, fault_id, added),
    )


def append_result(cursor, saved):
    cursor.execute(
        """
        SELECT created_at FROM repair_ticket_faults
        WHERE fault_id = %s AND ticket_id = %s
        """,
        (saved["fault_id"], saved["ticket_id"]),
    )
    fault = cursor.fetchone()
    if fault is None:
        raise RuntimeError("提交记录关联的故障记录缺失")
    return {
        "ticket_id": saved["ticket_id"],
        "fault_id": saved["fault_id"],
        "fault_description": saved["fault_description"],
        "added": saved["result_added"],
        "created_at": fault["created_at"],
    }
