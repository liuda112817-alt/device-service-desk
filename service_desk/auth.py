import os
import hashlib
import secrets
import psycopg2
import datetime
from typing import Optional
from pwdlib import PasswordHash
from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor

from service_desk.paths import ENV_FILE

load_dotenv(ENV_FILE)

# 初始化 Argon2id 密码哈希器
password_hasher = PasswordHash.recommended()


class AccountActivationConflictError(RuntimeError):
    """邀请码对应的账号或员工编号已经存在。"""


def get_db_connection():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("未在 .env 中配置 DATABASE_URL")
    return psycopg2.connect(db_url)

def get_user_by_username(username: str) -> Optional[dict]:
    """根据用户名查询员工信息"""
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT user_id, username, password_hash, role FROM users WHERE username = %s",
                (username,)
            )
            return cursor.fetchone()
    finally:
        conn.close()

def get_user_id_by_token(raw_token: str) -> Optional[str]:
    """
    根据明文 Token 查找有效会话。
    命中且未过期、未吊销时返回 user_id，否则返回 None。
    """
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT user_id FROM user_sessions
                WHERE token_hash = %s
                  AND expires_at > CURRENT_TIMESTAMP
                  AND is_revoked = FALSE
                """,
                (token_hash,),
            )
            row = cursor.fetchone()
            return row[0] if row else None
    finally:
        conn.close()

def activate_user_invitation(raw_token: str, plain_password: str) -> str:
    """
    使用邀请码激活账号并设置密码。
    返回：新建的用户 user_id。
    抛出异常情况：
    - ValueError: 邀请码无效、过期或已使用
    - AccountActivationConflictError: 对应账号或员工编号已存在
    """
    if not raw_token or not raw_token.strip():
        raise ValueError("邀请码不能为空")
    if not plain_password or len(plain_password) < 6:
        raise ValueError("密码长度不能少于 6 位")

    token_hash = hashlib.sha256(raw_token.strip().encode("utf-8")).hexdigest()

    # 生成密码哈希
    password_hash = password_hasher.hash(plain_password)

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # 核心原子操作：带条件的 UPDATE，自动加行级排他锁
            cursor.execute(
                """
                UPDATE user_invitations
                SET used_at = CURRENT_TIMESTAMP
                WHERE token_hash = %s
                  AND used_at IS NULL
                  AND expires_at > CURRENT_TIMESTAMP
                RETURNING user_id, username, role
                """,
                (token_hash,)
            )
            invite = cursor.fetchone()

            # 如果查不到更新结果，说明邀请码无效、已过期或已被抢占
            if not invite:
                raise ValueError("邀请码无效、已过期或已被使用")

            # 插入用户表
            try:
                cursor.execute(
                    """
                    INSERT INTO users (user_id, username, password_hash, role)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (invite["user_id"], invite["username"], password_hash, invite["role"])
                )
            except psycopg2.errors.UniqueViolation as e:
                raise AccountActivationConflictError("账号或员工编号已存在，无法激活") from e

        # 提交事务（包含更新邀请和插入用户）
        conn.commit()
        return invite["user_id"]

    except Exception:
        # 回滚这次事务，撤销对邀请码的消费。
        conn.rollback()
        raise
    finally:
        conn.close()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """校验密码（明文与数据库哈希比对）"""
    return password_hasher.verify(plain_password, hashed_password)

def create_session(user_id: str) -> str:
    """
    为用户创建新会话。
    返回：明文 Token（发给客户端），数据库里只存哈希。
    """
    # 生成随机 Token（比如 32 字节）
    raw_token = secrets.token_urlsafe(32)

    # 计算 SHA-256 哈希
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    # 设置过期时间（24小时后）
    expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=24)

    # 存入数据库
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO user_sessions (token_hash, user_id, expires_at)
                VALUES (%s, %s, %s)
                """,
                (token_hash, user_id, expires_at)
            )
            conn.commit()
    finally:
        conn.close()

    return raw_token

def get_user_role(user_id: str) -> str | None:
    """获取员工角色"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT role FROM users WHERE user_id = %s", (user_id,))
            row = cursor.fetchone()
            return row[0] if row else None
    finally:
        conn.close()

# ==========================================
# 测试账号初始化工具（供本地开发使用）
# ==========================================
def create_test_users():
    """运行一次即可，往数据库插入两个测试员工"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 如果用户已存在则跳过，避免报错
            cursor.execute("SELECT user_id FROM users WHERE username = 'liuyifan'")
            if not cursor.fetchone():
                # 为 U001 生成密码哈希（密码设为 123456）
                hash_u001 = password_hasher.hash("123456")
                cursor.execute(
                    "INSERT INTO users (user_id, username, password_hash, role) VALUES ('U001', 'liuyifan', %s, 'employee')",
                    (hash_u001,)
                )

                # 为 U002 生成密码哈希（密码设为 123456）
                hash_u002 = password_hasher.hash("123456")
                cursor.execute(
                    "INSERT INTO users (user_id, username, password_hash, role) VALUES ('U002', 'zhangsan', %s, 'employee')",
                    (hash_u002,)
                )
                conn.commit()
                print(" 测试员工已成功插入数据库。")
            else:
                print(" 测试员工已存在，无需重复插入。")
    finally:
        conn.close()

if __name__ == "__main__":
    create_test_users()
