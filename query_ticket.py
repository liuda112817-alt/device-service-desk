import os
import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from ticket_operations import TicketNotFoundError, TicketOwnershipError

load_dotenv()

def get_ticket(ticket_id):
    """
    根据工单编号查询工单信息。
    找到返回包含六个字段的字典，没找到返回 None。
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
            SELECT ticket_id, reporter_id, device_id, fault_description, status, created_at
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
