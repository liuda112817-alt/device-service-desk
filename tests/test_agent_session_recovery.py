from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage

from service_desk import api
from service_desk.workflows import service_desk_graph as desk_graph


@pytest.fixture
def repair_device(repair_database, monkeypatch):
    monkeypatch.delenv("MCP_TEST_DROP_WRITE_RECEIPT", raising=False)
    repair_database("INSERT INTO devices (device_id, device_name, user_id) VALUES ('D-1', '显示器', 'U001')")
    return "D-1"


@pytest.fixture
def configure_model(monkeypatch):
    """固定模型输出，其余调用继续经过真实的 HTTP、图和 MCP。"""

    def configure(intent, **draft_fields):
        def structured_output(schema, *, include_raw):
            async def extract(prompt):
                if schema is desk_graph.IntentSchema:
                    text = prompt.splitlines()[-1]
                    fields = {"intent": "other" if text == "查我的待处理工单" else intent}
                else:
                    fields = draft_fields
                return {"raw": AIMessage(content=""), "parsed": schema(**fields), "parsing_error": None}

            return SimpleNamespace(ainvoke=extract)

        def bind_tools(tools):
            async def decide(messages):
                assert messages[-1].text == "查我的待处理工单"
                name = "list_assigned_tickets"
                assert any(tool["function"]["name"] == name for tool in tools)
                return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "assigned"}])

            return SimpleNamespace(ainvoke=decide)

        async def answer(messages):
            return AIMessage(content=messages[-1].text)

        model = SimpleNamespace(with_structured_output=structured_output, bind_tools=bind_tools, ainvoke=answer)
        monkeypatch.setattr(api, "get_llm", lambda: model)

    return configure


@asynccontextmanager
async def agent_client(run_api, password, user_id="U001", *, transport=None):
    async with run_api() as base_url, httpx.AsyncClient(
        base_url=base_url, trust_env=False, timeout=30, transport=transport,
    ) as client:
        login = await client.post("/auth/login", json={"username": user_id, "password": password})
        assert login.status_code == 200, login.text
        assert login.json()["user_id"] == user_id
        client.headers["Authorization"] = f"Bearer {login.json()['token']}"
        yield client


async def say(client, message):
    response = await client.post("/agent/messages", json={"message": message})
    assert response.status_code == 200, response.text
    return response.json()


async def read_session(client):
    response = await client.get("/agent/session")
    assert response.status_code == 200, response.text
    return response.json()


def confirm_body(turn):
    assert turn["status"] == "awaiting_approval"
    return {"interrupt_id": turn["approval"]["interrupt_id"], "action": "confirm"}


def repair_rows(repair_database):
    return (
        repair_database("SELECT ticket_id, device_id, status FROM repair_tickets ORDER BY ticket_id"),
        repair_database("SELECT ticket_id, fault_id, fault_description FROM repair_ticket_faults ORDER BY fault_id"),
        repair_database("SELECT request_id, operation_type, ticket_id, fault_id FROM repair_requests ORDER BY request_id"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "append"])
async def test_restart_retries_committed_repair_with_original_key(
    operation, run_api, account_password, repair_device, repair_database, configure_model, monkeypatch,
):
    description = "黑屏" if operation == "create" else "维修时发现屏幕闪烁"
    async with agent_client(run_api, account_password) as client:
        if operation == "append":
            initial = await client.post(
                "/tickets", headers={"Idempotency-Key": "seed-ticket"},
                json={"device_id": repair_device, "fault_description": "黑屏"},
            )
            assert initial.status_code == 201, initial.text
            ticket_id = initial.json()["ticket_id"]
            configure_model("append_fault", ticket_id=ticket_id, fault_description=description)
            write_name = "append_ticket_fault"
            message = f"为 {ticket_id} 补充故障：{description}"
        else:
            configure_model("create_ticket", device_id=repair_device, fault_description=description)
            write_name = "create_repair_ticket"
            message = f"{repair_device} {description}，帮我报修"

        write = Mock(wraps=getattr(api, write_name))
        monkeypatch.setattr(api, write_name, write)
        approval = confirm_body(await say(client, message))
        # HTTP 版每次请求都会启动 MCP 子进程，因此只在第一次写入时打开丢回执开关。
        with monkeypatch.context() as env:
            env.setenv("MCP_TEST_DROP_WRITE_RECEIPT", "1")
            response = await client.post("/agent/approval", json=approval)
        assert response.status_code == 200, response.text
        uncertain = response.json()
        assert uncertain["status"] == "awaiting_retry"
        assert any("模拟工单回执丢失" in item["content"] for item in uncertain["messages"])
        old_auth = client.headers["Authorization"]

    before = repair_rows(repair_database)
    tickets, faults, requests = before
    assert len(tickets) == 1
    assert len(requests) == len(faults) == (1 if operation == "create" else 2)
    [(request_id, _, ticket_id, fault_id)] = [row for row in requests if row[1] == operation]
    assert (ticket_id, fault_id, description) in faults
    assert write.call_count == 1
    first_call = write.call_args
    assert request_id == (first_call.kwargs["request_id"] if operation == "create" else first_call.args[-1])

    repair_database("UPDATE user_sessions SET is_revoked = TRUE WHERE user_id = 'U001'")
    async with agent_client(run_api, account_password) as client:
        denied = await client.get("/agent/session", headers={"Authorization": old_auth})
        assert denied.status_code == 401
        restored = await read_session(client)
        assert restored["status"] == "awaiting_retry"
        assert restored["pending_approval"] is None
        assert "request_id" not in restored["draft"]
        assert restored["recovery"] == uncertain["recovery"]
        actions = restored["recovery"]["actions"]
        assert [action["message"] for action in actions] == ["重试", "查我的报修", "停止重试"]
        assert write.call_count == 1

        submitted = await say(client, actions[0]["message"])
        assert submitted["status"] == "idle"
        assert submitted["recovery"] is None
        result = (await read_session(client))["draft"]
        assert result["status"] == "已提交"
        assert result["ticket_id"] == ticket_id
        if operation == "append":
            assert result["fault_id"] == fault_id
            assert result["added"] is True

    assert write.call_args_list == [first_call, first_call]
    assert repair_rows(repair_database) == before


@pytest.mark.asyncio
async def test_restart_retries_when_database_committed_before_graph_saved_receipt(
    run_api, account_password, repair_device, repair_database, configure_model, monkeypatch,
):
    configure_model("create_ticket", device_id=repair_device, fault_description="黑屏")
    write = Mock(wraps=api.create_repair_ticket)
    monkeypatch.setattr(api, "create_repair_ticket", write)
    submit_repair = desk_graph.submit_repair

    async def fail_after_commit(*args, **kwargs):
        result = await submit_repair(*args, **kwargs)
        assert result["draft"]["status"] == "已提交"
        raise RuntimeError("模拟图收到回执后、保存结果前退出")

    async with agent_client(run_api, account_password) as client:
        approval = confirm_body(await say(client, f"给 {repair_device} 报修，显示器黑屏"))
        with monkeypatch.context() as patch:
            patch.setattr(desk_graph, "submit_repair", fail_after_commit)
            response = await client.post("/agent/approval", json=approval)
        assert response.status_code == 500, response.text

    before = repair_rows(repair_database)
    assert all(len(table) == 1 for table in before)
    ticket_id = before[0][0][0]
    async with agent_client(run_api, account_password) as client:
        restored = await read_session(client)
        assert restored["status"] == "awaiting_retry"
        assert restored["draft"]["status"] == "已确认提交"
        assert restored["pending_approval"] is None
        assert "原提交标识" in restored["recovery"]["hint"]
        assert (await say(client, "你好"))["status"] == "awaiting_retry"
        assert write.call_count == 1

        await say(client, restored["recovery"]["actions"][0]["message"])
        draft = (await read_session(client))["draft"]
        assert draft["status"] == "已提交" and draft["ticket_id"] == ticket_id
    first_call = write.call_args_list[0]
    assert write.call_args_list == [first_call, first_call]
    assert repair_rows(repair_database) == before


@pytest.mark.asyncio
async def test_restart_reconciles_lost_claim_receipt_without_another_write(
    run_api, account_password, repair_device, repair_database, configure_model, monkeypatch,
):
    repair_database(
        """INSERT INTO users (user_id, username, password_hash, role)
           SELECT 'T001', 'T001', password_hash, 'technician' FROM users WHERE user_id = 'U001'""",
    )
    repair_database(
        """INSERT INTO repair_tickets (ticket_id, reporter_id, device_id, fault_description)
           VALUES ('TICKET-1', 'U001', %s, '黑屏')""", (repair_device,),
    )
    configure_model("claim_ticket", ticket_id="TICKET-1")
    claim_ticket = api.claim_ticket

    def fail_after_claim(*args, **kwargs):
        claim_ticket(*args, **kwargs)
        raise RuntimeError("模拟接单已写入、工单接口未返回成功回执")

    claim = Mock(side_effect=fail_after_claim)
    monkeypatch.setattr(api, "claim_ticket", claim)
    async with agent_client(run_api, account_password, "T001") as client:
        approval = confirm_body(await say(client, "接单 TICKET-1"))
        response = await client.post("/agent/approval", json=approval)
        assert response.status_code == 200, response.text
        uncertain = response.json()
        assert uncertain["status"] == "awaiting_reconciliation"

    async with agent_client(run_api, account_password, "T001") as client:
        restored = await read_session(client)
        assert restored["status"] == "awaiting_reconciliation"
        assert restored["pending_approval"] is None
        assert restored["draft"]["ticket_id"] == "TICKET-1"
        assert restored["recovery"] == uncertain["recovery"]
        [action] = restored["recovery"]["actions"]
        assert action["message"] == "查我的待处理工单"
        hint = await say(client, "重试")
        assert hint["status"] == "awaiting_reconciliation"
        assert any("我的待处理工单" in item["content"] for item in hint["messages"])
        query = await say(client, action["message"])
        assert any("TICKET-1" in item["content"] and "in_progress" in item["content"] for item in query["messages"])

    claim.assert_called_once_with("TICKET-1", "T001")
    assert repair_database("SELECT status, assignee_id FROM repair_tickets") == [("in_progress", "T001")]


@pytest.mark.asyncio
async def test_restart_continues_collecting_the_same_draft(
    run_api, account_password, repair_device, repair_database, configure_model,
):
    configure_model("create_ticket", fault_description="黑屏")
    message = "显示器黑屏了，帮我报修"
    async with agent_client(run_api, account_password) as client:
        turn = await say(client, message)
        assert turn["status"] == "collecting"
        assert any(repair_device in item["content"] for item in turn["messages"])

    async with agent_client(run_api, account_password) as client:
        restored = await read_session(client)
        assert restored["status"] == "collecting"
        assert restored["pending_approval"] is None
        assert restored["draft"]["device_id"] is None
        assert restored["draft"]["fault_description"] == "黑屏"
        assert restored["messages"] == [{"role": "user", "content": message}, *turn["messages"]]

        ready = await say(client, repair_device)
        assert ready["status"] == "awaiting_approval"
        assert (ready["approval"]["device_id"], ready["approval"]["fault_description"]) == (repair_device, "黑屏")

    assert repair_rows(repair_database) == ([], [], [])


class LostApprovalResponse(httpx.AsyncHTTPTransport):
    async def handle_async_request(self, request):
        response = await super().handle_async_request(request)
        if request.url.path == "/agent/approval":
            assert response.status_code == 200
            await response.aclose()
            raise httpx.ReadError("模拟浏览器丢失确认接口的响应", request=request)
        return response


@pytest.mark.asyncio
async def test_restart_reads_completed_submission_after_browser_lost_response(
    run_api, account_password, repair_device, repair_database, configure_model, monkeypatch,
):
    configure_model("create_ticket", device_id=repair_device, fault_description="黑屏")
    write = Mock(wraps=api.create_repair_ticket)
    monkeypatch.setattr(api, "create_repair_ticket", write)

    async with agent_client(run_api, account_password, transport=LostApprovalResponse()) as client:
        approval = confirm_body(await say(client, f"给 {repair_device} 报修，显示器黑屏"))
        with pytest.raises(httpx.ReadError, match="模拟浏览器丢失确认接口的响应"):
            await client.post("/agent/approval", json=approval)

    before = repair_rows(repair_database)
    assert all(len(table) == 1 for table in before)
    ticket_id = before[0][0][0]
    async with agent_client(run_api, account_password) as client:
        restored = await read_session(client)
        assert restored["status"] == "idle"
        assert restored["pending_approval"] is None
        assert restored["recovery"] is None
        assert restored["draft"]["status"] == "已提交"
        assert restored["draft"]["ticket_id"] == ticket_id
        assert (await client.post("/agent/approval", json=approval)).status_code == 409

    assert write.call_count == 1
    assert repair_rows(repair_database) == before
