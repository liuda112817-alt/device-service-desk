import os
import sys
import hashlib
import secrets
import datetime
import argparse
import psycopg2
from dotenv import load_dotenv
from pathlib import Path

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
    # argparse 是 Python 内置的“命令行参数解析器”。
    parser = argparse.ArgumentParser(description="生成员工邀请码")
    parser.add_argument("--username", required=True, help="员工登录账号，如 liuyi")
    parser.add_argument("--role", default="employee", choices=["employee", "dispatcher", "technician"], help="新邀请的员工角色，过期重发时保留原角色")
    parser.add_argument("--expire_days", type=int, default=7, help="邀请码有效期（天）")
    args = parser.parse_args()

    username = args.username.strip()
    if not 1 <= len(username) <= 50:
        parser.error("账号去除首尾空白后须为 1–50 个字符")
    if args.expire_days < 1:
        parser.error("邀请码有效期至少为 1 天")
    try:
        expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=args.expire_days)
    except OverflowError:
        parser.error("邀请码有效期超出可用的日期范围")

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 1. 检查该用户名是否已经开户
            cursor.execute("SELECT user_id FROM users WHERE username = %s", (username,))
            if cursor.fetchone():
                print(f"账号 '{username}' 已经开户，无法重复邀请。")
                sys.exit(1)

            # 随机邀请码，32 个字节（256 位）的随机数据，并把它转换成 URL 安全的字符串格式
            raw_token = secrets.token_urlsafe(32)
            # 调用 SHA-256 哈希算法处理邀请码，准备存入数据库
            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

            # 新账号预留编号；过期且未使用的邀请只更新邀请码和有效期。
            cursor.execute(
                """
                INSERT INTO user_invitations (token_hash, user_id, username, role, expires_at)
                VALUES (%s, generate_user_id(), %s, %s, %s)
                ON CONFLICT (username) DO UPDATE
                SET token_hash = EXCLUDED.token_hash,
                    expires_at = EXCLUDED.expires_at
                WHERE user_invitations.used_at IS NULL
                  AND user_invitations.expires_at <= CURRENT_TIMESTAMP
                RETURNING user_id, role
                """,
                (token_hash, username, args.role, expires_at),
            )
            invitation = cursor.fetchone()
            if invitation is None:
                print(f"账号 '{username}' 已有有效邀请或已使用邀请，无法重复发放。")
                sys.exit(1)

            user_id, role = invitation
            conn.commit()

            # 提交后显示一次明文邀请码。
            print("\n" + "="*50)
            print(" 邀请创建成功！")
            print(f" 员工账号: {username}")
            print(f" 预留编号: {user_id}")
            print(f" 岗位角色: {role}")
            print(f" 过期时间: {expires_at.astimezone().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f" 邀请码:   \033[1;32m{raw_token}\033[0m")
            print("="*50)
            print(" 请立即将此邀请码发给员工，它只会显示这一次！\n")

    except Exception as e:
        conn.rollback()
        print(f" 数据库操作失败: {e}")
        sys.exit(1)
    finally:
        conn.close()

if __name__ == "__main__":
    main()
