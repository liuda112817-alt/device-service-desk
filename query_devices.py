import os
import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor

load_dotenv()

class DeviceNotFoundError(LookupError):
    """请求的设备不存在；与程序自身的 KeyError 等错误区分。"""


class DeviceOwnershipError(PermissionError):
    """当前员工无权操作该设备。"""


def get_devices_by_user(user_id):
    """
    根据员工标识查询其名下设备。
    返回字典组成的列表，没有设备返回 []。
    数据库异常直接抛出给调用方。
    """
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("未在 .env 文件中找到 DATABASE_URL 配置")
    
    conn = None
    cursor = None
    try:
        conn = psycopg2.connect(db_url)
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        sql = "SELECT device_id, device_name, user_id FROM devices WHERE user_id = %s"

        cursor.execute(sql, (user_id,))

        # fetchall()按条件查多条（如查 U001 的所有设备）,没数据时返回 [](空列表)
        row = cursor.fetchall()
        return row 
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()

def get_device_for_user(device_id, current_user_id, *, cursor=None):
    """
    查询设备并检查归属：
    1. 设备存在且属于当前员工：返回设备字典。
    2. 设备不存在：抛出 LookupError。
    3. 设备存在但属于其他员工：抛出 PermissionError。
    4. 数据库操作失败：继续抛出原来的数据库异常（psycopg2.Error）。
    """
    conn = None
    owns_cursor = cursor is None
    try:
        if owns_cursor:
            db_url = os.getenv("DATABASE_URL")
            if not db_url:
                raise ValueError("未在 .env 文件中找到 DATABASE_URL 配置")
            conn = psycopg2.connect(db_url, connect_timeout=5)
            cursor = conn.cursor(cursor_factory=RealDictCursor)

        sql = "SELECT device_id, device_name, user_id FROM devices WHERE device_id = %s"
        cursor.execute(sql, (device_id,))
        device = cursor.fetchone()

        if device is None:
            raise DeviceNotFoundError(f"设备 {device_id} 不存在")
        
        if device['user_id'] != current_user_id:
            raise DeviceOwnershipError(f"设备 {device_id} 不属于员工 {current_user_id}，无权操作")
        
        return device
    finally:
        if owns_cursor and cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()
    

if __name__ == "__main__":
    # 模拟四个场景
    test_cases = [
        ("DEV-001", "U001"),  # 允许
        ("DEV-003", "U001"),  # 拒绝（属于 U002）
        ("DEV-999", "U001"),  # 不存在
        ("DEV-003", "U002")   # 允许
    ]

    for dev_id, user_id in test_cases:
        print(f"--- 测试: 员工 {user_id} 查询设备 {dev_id} ---")
        try:
            device = get_device_for_user(dev_id, user_id)
            print(f" 允许操作：找到设备 {device['device_id']} ({device['device_name']})")
        except DeviceNotFoundError as e:
            print(f" 设备不存在: {e}")
        except DeviceOwnershipError as e:
            print(f" 权限拒绝: {e}")
        except Exception as e:
            # 用于捕获数据库异常（如 psycopg2.Error）
            print(f" 系统异常: {e}")
        print()
    # test_users = ['U001', 'U002', 'U999']
    
    # for user in test_users:
    #     print(f"--- 测试员工: {user} ---")
    #     try:
    #         devices = get_devices_by_user(user)
    #         if not devices:
    #             print(f"员工 {user} 名下没有登记任何设备。")
    #         else:
    #             print(f"共找到 {len(devices)} 台设备：")
    #             for dev in devices:
    #                 print(f"  - 设备编号: {dev['device_id']}, 名称: {dev['device_name']}")
    #     except Exception as e:
    #         print(f"查询发生异常: {e}")
    #     print()
