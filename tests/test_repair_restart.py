import asyncio
import os
import sys

import httpx
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from service_desk.mcp_tools.mcp_policy_client import mcp_server_params
from service_desk.paths import PROJECT_ROOT
from service_desk.workflows.policy_draft_graph import build_graph


CLI = """
import asyncio
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from service_desk.mcp_tools import api_session
from service_desk.workflows import policy_draft_graph as graph

api_session._read_password = lambda: os.environ["TEST_CLI_PASSWORD"]

class OfflineModel:
    device_id = None
    description = None

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        assert sys.argv[2] == 'start', '恢复过程不应重新调用模型'
        question = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        if question == 'D-1':
            self.device_id = question
            return AIMessage(content='')
        self.description = question
        return AIMessage(content='', tool_calls=[{'name': 'list_my_devices', 'args': {}, 'id': 'list-1'}])

    def with_structured_output(self, schema, *, include_raw):
        assert include_raw

        async def extract(prompt):
            assert self.description in prompt
            return {
                'raw': AIMessage(content='', usage_metadata={
                    'input_tokens': 8, 'output_tokens': 3, 'total_tokens': 11,
                }),
                'parsed': schema(device_id=self.device_id, fault_description=self.description),
                'parsing_error': None,
            }

        return SimpleNamespace(ainvoke=extract)

graph.get_llm = OfflineModel
logging.basicConfig(format='%(message)s')
graph.logger.setLevel(logging.INFO)
asyncio.run(graph.main(checkpoint_path=Path(sys.argv[1])))
"""


@pytest.fixture
def repair_device(repair_database):
    repair_database("INSERT INTO devices (device_id, device_name, user_id) VALUES ('D-1', '显示器', 'U001')")


async def run_cli(checkpoint_path, api_base_url, phase, commands, *, password, username="U001", drop_receipt=False):
    env = {
        **os.environ,
        "API_BASE_URL": api_base_url,
        "TEST_CLI_PASSWORD": password,
        "MCP_TEST_DROP_WRITE_RECEIPT": "1" if drop_receipt else "0",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-X", "utf8", "-c", CLI, str(checkpoint_path), phase,
        cwd=PROJECT_ROOT, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdin = f"{username}\n{commands}".encode("utf-8")
        stdout, stderr = await asyncio.wait_for(proc.communicate(stdin), timeout=30)
    except TimeoutError:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        pytest.fail(f"报修进程 {phase} 超时")
    output = b"\n".join((stdout, stderr)).decode("utf-8", errors="replace")
    assert proc.returncode == 0, output
    return output


async def read_checkpoint(checkpoint_path):
    config = {"configurable": {"thread_id": "session_U001"}}
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        return await build_graph(None, None, None, saver).aget_state(config)


@pytest.mark.asyncio
async def test_restart_resumes_pending_approval_and_cancel_does_not_write(
    repair_database, repair_device, tmp_path, api_base_url, account_password,
):
    checkpoint_path = tmp_path / "data" / "repair_checkpoints.sqlite"
    description = "显示器接电后反复闪烁"
    long_description = "故" * 501
    first = await run_cli(
        checkpoint_path, api_base_url, "start",
        f"新建\n{long_description}\n{description}\n未登记设备\nd-1\n\n",
        password=account_password,
    )
    assert "故障描述不能超过 500 字符" in first
    assert "该编号不在本人设备列表中" in first
    before = await read_checkpoint(checkpoint_path)
    assert len(before.interrupts) == 1, first
    assert before.interrupts[0].value == {"device_id": "D-1", "fault_description": description, "status": "等待确认"}
    assert before.values["trace_id"]
    assert "submit_execute" not in first
    logs = [line for line in first.splitlines() if line.startswith("model_execute |")]
    assert [log.split("stage=", 1)[1].split(" |", 1)[0] for log in logs] == [
        "draft_decision", "draft_extract", "draft_decision", "draft_extract",
    ]
    assert all(f"trace_id={before.values['trace_id']} |" in log and "status=success |" in log for log in logs)
    assert all("total_tokens=unknown" in log for log in logs[::2])
    assert all("input_tokens=8 | output_tokens=3 | total_tokens=11" in log for log in logs[1::2])

    other = await run_cli(checkpoint_path, api_base_url, "other", "\n", username="U002", password=account_password)
    assert "请选择操作" in other and "未完成的报修草稿" not in other

    resumed = await run_cli(checkpoint_path, api_base_url, "resume", "取消\n", password=account_password)
    assert repair_database("SELECT count(*) FROM user_sessions WHERE user_id = 'U001'") == [(2,)]
    after = await read_checkpoint(checkpoint_path)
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
async def test_restart_retries_lost_receipt_with_original_request(
    repair_database, repair_device, tmp_path, api_base_url, login_token, account_password,
):
    checkpoint_path = tmp_path / "data" / "repair_checkpoints.sqlite"
    token = await login_token()
    description = "显示器使用五分钟后自动熄灭"
    first = await run_cli(
        checkpoint_path, api_base_url, "start", f"新建\n{description}\nD-1\n确认\n\n",
        password=account_password, drop_receipt=True,
    )
    before = await read_checkpoint(checkpoint_path)
    assert "模拟工单回执丢失" in first
    assert before.values["draft"]["status"] == "提交结果待确认"
    submission = before.values["submit_data"]
    trace_id = before.values["trace_id"]
    rows = repair_database("SELECT ticket_id, request_id, device_id, fault_description FROM repair_requests")
    assert len(rows) == 1
    ticket_id = rows[0][0]
    assert rows == [(ticket_id, submission["request_id"], "D-1", description)]
    assert trace_id and submission["request_id"]

    repair_database("UPDATE user_sessions SET is_revoked = TRUE WHERE user_id = 'U001'")
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.get(f"{api_base_url}/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401
        response = await client.get(f"{api_base_url}/devices/me", headers={"X-User-ID": "U001"})
        assert response.status_code == 401

    server_params = mcp_server_params(api_base_url, token)
    async with stdio_client(server_params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        denied = await session.call_tool(
            "create_repair_ticket",
            arguments={"device_id": "D-1", "fault_description": description, "request_id": submission["request_id"]},
        )
        receipt = denied.structured_content or {}
        assert not denied.is_error and receipt.get("result", receipt)["submission_outcome"] == "authentication_required"

    resumed = await run_cli(checkpoint_path, api_base_url, "resume", "重试\n", password=account_password)
    assert repair_database("SELECT count(*) FROM user_sessions WHERE user_id = 'U001' AND NOT is_revoked") == [(1,)]
    after = await read_checkpoint(checkpoint_path)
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
    assert repair_database("SELECT ticket_id, fault_description FROM repair_tickets") == [(ticket_id, description)]
    assert repair_database("SELECT ticket_id, fault_description FROM repair_ticket_faults") == [(ticket_id, description)]
    assert repair_database("SELECT ticket_id, request_id, device_id, fault_description FROM repair_requests") == rows
