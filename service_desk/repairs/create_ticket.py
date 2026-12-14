import os
import uuid
import psycopg2
from dotenv import load_dotenv
from psycopg2 import errors
from psycopg2.extras import RealDictCursor
from service_desk.paths import ENV_FILE
from service_desk.query_devices import DeviceNotFoundError, DeviceOwnershipError, get_device_for_user
from service_desk.repairs.ticket_operations import RequestConflictError, clean_text, save_request

load_dotenv(ENV_FILE)

# 定义业务异常
class PendingTicketExistsError(Exception):
    """设备已有未关闭的工单"""
    pass

def create_repair_ticket(device_id, fault_description, current_user_id, request_id):
    """
    创建一张新的报修工单
    返回：创建成功的工单字典（包含数据库生成的默认值）
    """
    device_id = clean_text(device_id, "设备编号", 50)
    clean_description = clean_text(fault_description, "故障描述", 500)
    request_id = clean_text(request_id, "提交标识", 100)
    
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("未在 .env 文件中找到 DATABASE_URL 配置")
    
    conn = None
    cursor = None
    try:
        conn = psycopg2.connect(db_url, connect_timeout=5)
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        # 查询旧提交记录（是否有过同样的 request_id）
        sql_check_req = """
            SELECT device_id, fault_description, ticket_id, operation_type 
            FROM repair_requests 
            WHERE reporter_id = %s AND request_id = %s
        """
        cursor.execute(sql_check_req, (current_user_id, request_id))
        existing_req = cursor.fetchone()

        if existing_req:
            # 已存在提交记录，判断内容是否一致
            if (existing_req['operation_type'] == 'create'
                    and existing_req['device_id'] == device_id
                    and existing_req['fault_description'] == clean_description):
                # 内容一致，直接返回原工单（哪怕原工单现在已经 closed 了也照样返回）
                cursor.execute( 
                    """
                    SELECT ticket_id, reporter_id, device_id, fault_description, status, created_at 
                    FROM repair_tickets 
                    WHERE ticket_id = %s
                    """,
                    (existing_req['ticket_id'],)
                    )
                return cursor.fetchone()
            else:
                # 同标识但内容不同，抛出冲突异常
                raise RequestConflictError("相同的提交标识，但操作类型、设备或故障描述与原记录不一致")

        # 验证设备与归属
        # 如果设备不存在会抛 LookupError，不属于本人会抛 PermissionError
        get_device_for_user(device_id, current_user_id, cursor=cursor)

        # 插入工单
        # 由程序生成工单编号 (UUID)
        new_ticket_id = str(uuid.uuid4())

        # 参数化插入并取得实际记录
        # 使用 RETURNING 让数据库把生成的 status 和 created_at 一并返回
        sql_insert_ticket = """
            INSERT INTO repair_tickets (ticket_id, reporter_id, device_id, fault_description)
            VALUES (%s, %s, %s, %s)
            RETURNING ticket_id, reporter_id, device_id, fault_description, status, created_at
        """

        # 注意：提交人使用 current_user_id，不传状态和时间，使用数据库默认值
        cursor.execute(sql_insert_ticket, (new_ticket_id, current_user_id, device_id, clean_description))

        # 获取 RETURNING 返回的完整字典
        new_ticket = cursor.fetchone()

        # 插入初始故障记录
        new_fault_id = str(uuid.uuid4())
        sql_insert_fault = """
            INSERT INTO repair_ticket_faults (fault_id, ticket_id, reporter_id, fault_description, created_at) 
            VALUES (%s, %s, %s, %s, %s)
        """
        cursor.execute(sql_insert_fault, (new_fault_id, new_ticket_id, current_user_id, clean_description, new_ticket["created_at"]))


        # 插入提交记录（与工单在同一个事务中，使用同一个连接）
        save_request(
            cursor, request_id=request_id, reporter_id=current_user_id,
            device_id=device_id, description=clean_description, ticket_id=new_ticket_id,
            operation_type="create", fault_id=new_fault_id, added=True,
        )

        conn.commit()
        return new_ticket
    except psycopg2.Error as db_err:
        # 发生任何数据库错误，立刻回滚事务，撤销刚才的写入
        if conn is not None:
            conn.rollback()
        
        # 处理并发冲突
        if isinstance(db_err, errors.UniqueViolation):
            # 如果发生唯一约束冲突，先回滚，然后重新查一次提交记录。
            # 因为在高并发下，两个完全相同的请求同时到达，A 先 commit 了。
            # B 在插入时触发了唯一约束，此时 B 应该识别出这是一次并发重试，返回 A 的结果。
            # 重新查询本身若发生数据库故障，应继续抛出，不能当成“没有旧提交”。
            cursor.execute(
                """
                SELECT device_id, fault_description, ticket_id, operation_type
                FROM repair_requests
                WHERE reporter_id = %s AND request_id = %s
                """,
                (current_user_id, request_id)
            )
            concurrent_req = cursor.fetchone()
            if concurrent_req:
                if (concurrent_req['operation_type'] == 'create'
                        and concurrent_req['device_id'] == device_id
                        and concurrent_req['fault_description'] == clean_description):
                    # 确实是并发重试，返回原工单
                    cursor.execute(
                        """
                        SELECT ticket_id, reporter_id, device_id, fault_description, status, created_at
                        FROM repair_tickets
                        WHERE ticket_id = %s""",
                        (concurrent_req['ticket_id'],)
                    )
                    return cursor.fetchone()
                else:
                    raise RequestConflictError("相同的提交标识，但操作类型、目标或故障描述与原记录不一致")
        
            # 明确处理已有待处理工单
            # 精准判断报错是否来自于我们创建的那个部分唯一索引
            if db_err.diag.constraint_name == 'repair_tickets_one_open_per_device':
                # 转成明确的业务异常，拒绝这次新申请
                raise PendingTicketExistsError(f"设备 {device_id} 已有一张未关闭的工单，不能重复创建。请去查看或补充信息。") from db_err

        # 其他数据库错误也必须抛出；否则函数会隐式返回 None。
        raise
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()
