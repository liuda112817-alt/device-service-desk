import os
import psycopg2
from dotenv import load_dotenv

from service_desk.paths import ENV_FILE

load_dotenv(ENV_FILE)

def fix_t001():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print(" 未找到 DATABASE_URL")
        return

    conn = None
    cursor = None
    try:
        conn = psycopg2.connect(db_url)
        cursor = conn.cursor()

        # 1. 使用参数化 UPDATE 语句
        sql = """
            UPDATE repair_tickets
            SET fault_description = %s
            WHERE ticket_id = %s
        """
        # 传入正确的描述和目标工单号
        cursor.execute(sql, ("线路接触不良", "T001"))

        # 2. 检查影响行数
        # rowcount 会返回被 UPDATE 影响的行数
        affected_rows = cursor.rowcount
        
        if affected_rows > 0:
            # 3. 明确提交事务
            # 提交后修改成为已提交结果；关闭连接会撤销仍未提交的事务。
            conn.commit()
            print(f" 修复成功！共更新了 {affected_rows} 行数据。")
        else:
            print(f" 未找到工单 T001，没有数据被更新。")

    except psycopg2.Error as db_err:
        # 如果出错，最好回滚事务，保证数据一致性
        if conn is not None:
            conn.rollback()
        print(f" 数据库异常: {db_err}")
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()

if __name__ == "__main__":
    fix_t001()
