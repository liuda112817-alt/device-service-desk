import asyncio
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage

from service_desk import api
from service_desk.workflows.service_desk_graph import DraftSchema, IntentSchema


@pytest.mark.asyncio
async def test_agent_approval_rejects_stale_and_foreign_ids_and_only_writes_once(
    api_base_url, login_token, repair_database, monkeypatch,
):
    """通过真实 HTTP 和 MCP 验证取消、过期确认及并发确认。"""
    monkeypatch.setenv("API_BASE_URL", api_base_url)
    monkeypatch.delenv("MCP_TEST_DROP_WRITE_RECEIPT", raising=False)
    repair_database("INSERT INTO devices VALUES ('D-1', '显示器', 'U001')")

    def structured_output(schema, *, include_raw):
        async def extract(_prompt):
            fields = {
                IntentSchema: {"intent": "create_ticket"},
                DraftSchema: {"device_id": "D-1", "fault_description": "黑屏"},
            }
            return {"raw": AIMessage(content=""), "parsed": schema(**fields[schema]), "parsing_error": None}
        return SimpleNamespace(ainvoke=extract)

    model = SimpleNamespace(bind_tools=lambda _tools: None, with_structured_output=structured_output)
    monkeypatch.setattr(api, "get_llm", lambda: model)
    owner = {"Authorization": f"Bearer {await login_token()}"}
    other = {"Authorization": f"Bearer {await login_token('U002')}"}

    async with httpx.AsyncClient(base_url=api_base_url, trust_env=False, timeout=30) as client:
        async def prepare_draft():
            response = await client.post(
                "/agent/messages", headers=owner, json={"message": "D-1 黑屏了，帮我报修"},
            )
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "awaiting_approval"
            approval = response.json()["approval"]
            assert (approval["device_id"], approval["fault_description"]) == ("D-1", "黑屏")
            return approval["interrupt_id"]

        async def decide(interrupt_id, *, action="confirm", headers=owner):
            return await client.post(
                "/agent/approval", headers=headers, json={"interrupt_id": interrupt_id, "action": action},
            )

        first_id = await prepare_draft()
        foreign = await decide(first_id, headers=other)
        assert foreign.status_code == 409, foreign.text

        cancelled = await decide(first_id, action="cancel")
        assert cancelled.status_code == 200, cancelled.text
        assert any("取消" in message["content"] for message in cancelled.json()["messages"])
        assert repair_database("SELECT ticket_id FROM repair_tickets") == []

        current_id = await prepare_draft()
        assert current_id != first_id
        stale = await decide(first_id)
        assert stale.status_code == 409, stale.text

        responses = await asyncio.gather(decide(current_id), decide(current_id))
        assert sorted(response.status_code for response in responses) == [200, 409]
        tickets = repair_database("SELECT ticket_id, reporter_id, device_id FROM repair_tickets")
        [(ticket_id, reporter_id, device_id)] = tickets
        assert (reporter_id, device_id) == ("U001", "D-1")
        assert repair_database("SELECT ticket_id FROM repair_requests") == [(ticket_id,)]
        assert repair_database("SELECT ticket_id FROM repair_ticket_faults") == [(ticket_id,)]

        view = await client.get("/agent/session", headers=owner)
        assert view.status_code == 200, view.text
        assert view.json()["pending_approval"] is None
        assert view.json()["draft"]["ticket_id"] == ticket_id
