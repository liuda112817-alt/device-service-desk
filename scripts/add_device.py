import sys
import argparse
import psycopg2
from psycopg2 import errors
from pathlib import Path
from dotenv import load_dotenv
import os

# 加载根目录的 .env
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

def get_db_connection():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print(" 错误：未在 .env 中找到 DATABASE_URL 配置")
        sys.exit(1)
    return psycopg2.connect(db_url)

def main():
    parser = argparse.ArgumentParser(description="登记设备并分配给员工")
    parser.add_argument("--device-id", required=True, help="设备编号，如 DEV-001")
    parser.add_argument("--device-name", required=True, help="设备名称，如 办公显示器")
    parser.add_argument("--username", required=True, help="员工登录账号，如 alice")
    args = parser.parse_args()

    device_id = args.device_id.strip().upper()
    device_name = args.device_name.strip()
    username = args.username.strip()

    if not device_id or not device_name or not username:
        print(" 错误：设备编号、名称和账号不能为空。")
        sys.exit(1)

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 1. 校验员工账号是否存在（已激活）
            cursor.execute("SELECT user_id, username FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            if not user:
                print(f" 错误：员工账号 '{username}' 不存在或尚未激活，无法分配设备。")
                sys.exit(1)

            user_id, real_username = user

            # 2. 写入设备数据
            try:
                cursor.execute(
                    """
                    INSERT INTO devices (device_id, device_name, user_id)
                    VALUES (%s, %s, %s)
                    """,
                    (device_id, device_name, user_id)
                )
            except errors.UniqueViolation as e:
                # 如果设备编号已存在，回滚并提示
                raise RuntimeError(f"设备编号 '{device_id}' 已存在，拒绝重复登记以防止覆盖原有归属。") from e

        # 3. 事务提交
        conn.commit()

        # 4. 打印结果
        print("\n" + "="*50)
        print(" 设备登记成功！")
        print(f" 设备编号: {device_id}")
        print(f" 设备名称: {device_name}")
        print(f" 归属员工: {real_username} (编号: {user_id})")
        print("="*50 + "\n")

    except RuntimeError as e:
        conn.rollback()
        print(f"\n 登记失败: {e}\n")
        sys.exit(1)
    except Exception as e:
        conn.rollback()
        print(f"\n 数据库操作失败: {e}\n")
        sys.exit(1)
    finally:
        conn.close()

if __name__ == "__main__":
    main()
