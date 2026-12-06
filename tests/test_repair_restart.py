import asyncio
import os
import shutil
import sys
from contextlib import closing
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg2
import pytest
from dotenv import dotenv_values
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from psycopg2 import sql
from psycopg2.extensions import make_dsn

from policy_draft_graph import PROJECT_DIR, build_graph


CLI = """
import asyncio
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
import policy_draft_graph as graph

class OfflineModel:
    device_id = None

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        assert sys.argv[2] == 'start', '恢复过程不应重新调用模型'
        question = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        if question == 'D-1':
            self.device_id = question
            return AIMessage(content='')
        return AIMessage(content='', tool_calls=[{'name': 'list_my_devices', 'args': {}, 'id': 'list-1'}])

    def with_structured_output(self, schema, *, include_raw):
        assert include_raw

        async def extract(prompt):
            return {
                'raw': AIMessage(content='', usage_metadata={
                    'input_tokens': 8, 'output_tokens': 3, 'total_tokens': 11,
                }),
                'parsed': schema(device_id=self.device_id, fault_description='黑屏'),
                'parsing_error': None,
            }

        return SimpleNamespace(ainvoke=extract)

graph.PROJECT_DIR = Path(sys.argv[1])
graph.get_llm = OfflineModel
logging.basicConfig(format='%(message)s')
graph.logger.setLevel(logging.INFO)
asyncio.run(graph.main())
"""


def query(dsn, statement):
    with closing(psycopg2.connect(dsn)) as conn, conn, conn.cursor() as cursor:
        cursor.execute(statement)
        return cursor.fetchall() if cursor.description else None


@pytest.fixture
def repair_database(monkeypatch):
    base_url = dotenv_values(PROJECT_DIR / ".env").get("DATABASE_URL") or ""
    target = urlsplit(base_url)
    if target.hostname not in ("localhost", "127.0.0.1", "::1") or target.path != "/repair_system":
        pytest.fail("重启测试需要在 .env 中配置本机 repair_system 数据库")

    schema = sql.Identifier(f"test_repair_restart_{uuid4().hex}")
    dsn = make_dsn(base_url, options=f"-c search_path={schema.string}")
    query(base_url, sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        with closing(psycopg2.connect(dsn)) as conn, conn, conn.cursor() as cursor:
            for migration in sorted((PROJECT_DIR / "sql").glob("*.sql")):
                cursor.execute(migration.read_text(encoding="utf-8-sig"))
            cursor.execute("INSERT INTO devices(device_id, device_name, user_id) VALUES ('D-1', '显示器', 'U001')")
        monkeypatch.setenv("DATABASE_URL", dsn)

        def query_repair(statement):
            return query(dsn, statement)

        yield query_repair
    finally:
        query(base_url, sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


@pytest.fixture
def cli_dir(tmp_path):
    shutil.copyfile(PROJECT_DIR / "mcp_policy_server.py", tmp_path / "mcp_policy_server.py")
    return tmp_path


async def run_cli(cli_dir, api_base_url, phase, commands, *, drop_receipt=False):
    env = {
        **os.environ,
        "API_BASE_URL": api_base_url,
        "MCP_API_TOKEN": "dev-token-u001",
        "MCP_TEST_DROP_WRITE_RECEIPT": "1" if drop_receipt else "0",
        "NO_PROXY": "127.0.0.1,localhost",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(PROJECT_DIR), os.getenv("PYTHONPATH")))),
    }
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-X", "utf8", "-c", CLI, str(cli_dir), phase,
        cwd=PROJECT_DIR, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(commands.encode("utf-8")), timeout=30)
    except TimeoutError:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        pytest.fail(f"报修进程 {phase} 超时")
    output = b"\n".join((stdout, stderr)).decode("utf-8", errors="replace")
    assert proc.returncode == 0, output
    return output


async def read_checkpoint(cli_dir):
    db_path = cli_dir / "data" / "repair_checkpoints.sqlite"
    config = {"configurable": {"thread_id": "session_U001"}}
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
        return await build_graph(None, None, None, saver).aget_state(config)


@pytest.mark.asyncio
async def test_restart_resumes_pending_approval_and_cancel_does_not_write(repair_database, cli_dir, api_base_url):
    first = await run_cli(cli_dir, api_base_url, "start", "新建\nD-1\n\n")
    before = await read_checkpoint(cli_dir)
    assert len(before.interrupts) == 1, first
    assert before.interrupts[0].value == {"device_id": "D-1", "fault_description": "黑屏", "status": "等待确认"}
    assert before.values["trace_id"]
    assert "submit_execute" not in first
    logs = [line for line in first.splitlines() if line.startswith("model_execute |")]
    assert [log.split("stage=", 1)[1].split(" |", 1)[0] for log in logs] == [
        "draft_decision", "draft_extract", "draft_decision", "draft_extract",
    ]
    assert all(f"trace_id={before.values['trace_id']} |" in log and "status=success |" in log for log in logs)
    assert all("total_tokens=unknown" in log for log in logs[::2])
    assert all("input_tokens=8 | output_tokens=3 | total_tokens=11" in log for log in logs[1::2])

    resumed = await run_cli(cli_dir, api_base_url, "resume", "取消\n")
    after = await read_checkpoint(cli_dir)
    assert "检测到未完成的报修草稿" in resumed
    assert "已取消本次报修" in resumed
    assert not after.interrupts
    assert after.values["draft"]["status"] == "已取消"
    assert after.values["trace_id"] == before.values["trace_id"]
    assert "submit_execute" not in resumed
    assert "model_execute" not in resumed
    for table in ("repair_tickets", "repair_ticket_faults", "repair_requests"):
        assert repair_database(f"SELECT count(*) FROM {table}") == [(0,)]


@pytest.mark.asyncio
async def test_restart_retries_lost_receipt_with_original_request(repair_database, cli_dir, api_base_url):
    first = await run_cli(cli_dir, api_base_url, "start", "新建\nD-1\n确认\n\n", drop_receipt=True)
    before = await read_checkpoint(cli_dir)
    assert "模拟工单回执丢失" in first
    assert before.values["draft"]["status"] == "提交结果待确认"
    submission = before.values["submit_data"]
    trace_id = before.values["trace_id"]
    rows = repair_database("SELECT ticket_id, request_id, device_id, fault_description FROM repair_requests")
    assert len(rows) == 1
    ticket_id = rows[0][0]
    assert rows == [(ticket_id, submission["request_id"], "D-1", "黑屏")]
    assert trace_id and submission["request_id"]

    resumed = await run_cli(cli_dir, api_base_url, "resume", "重试\n")
    after = await read_checkpoint(cli_dir)
    assert "检测到上次提交未收到回执" in resumed
    assert "报修工单提交成功" in resumed and ticket_id in resumed
    assert after.values["draft"]["status"] == "已提交"
    assert after.values["draft"]["ticket_id"] == ticket_id
    assert after.values["trace_id"] == trace_id
    assert after.values["submit_data"] == submission
    for output in (first, resumed):
        logs = [line for line in output.splitlines() if "submit_execute |" in line]
        assert len(logs) == 1, output
        assert f"trace_id={trace_id} |" in logs[0]
        assert f"request_id={submission['request_id']} |" in logs[0]
    assert repair_database("SELECT ticket_id FROM repair_tickets") == [(ticket_id,)]
    assert repair_database("SELECT ticket_id, fault_description FROM repair_ticket_faults") == [(ticket_id, "黑屏")]
    assert repair_database("SELECT ticket_id, request_id, device_id, fault_description FROM repair_requests") == rows
