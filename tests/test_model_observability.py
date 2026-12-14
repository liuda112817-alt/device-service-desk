import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from scripts import policy_graph
from service_desk.mcp_tools.mcp_policy_client import mcp_server_params
from service_desk.model_observability import TRACE_HEADER
from service_desk.rag import policy_qa
from service_desk.workflows import policy_draft_graph, service_desk_graph


USAGE = {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11}


def model_logs(caplog):
    return [
        dict(field.split("=", 1) for field in message.split(" | ")[1:])
        for message in caplog.messages if message.startswith("model_execute | ")
    ]


@pytest.fixture
def fake_policy_model(monkeypatch):
    chunks = [{
        "metadata": {"source": "借用规则.md", "section": "第三条 借用期限"},
        "text": "单次借用期限最长不得超过 7 个自然日。",
    }]
    monkeypatch.setattr(policy_qa, "retrieve_policy_chunks", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(policy_qa, "rerank_policy_chunks", lambda *args, **kwargs: chunks)
    invoke = Mock(return_value=AIMessage(content="最多 7 个自然日。(来源：[1])", usage_metadata=USAGE))
    monkeypatch.setattr(policy_qa, "get_llm", lambda: SimpleNamespace(invoke=invoke))
    return invoke


@pytest.mark.asyncio
async def test_policy_trace_crosses_mcp_and_fastapi(api_base_url, fake_policy_model, caplog, login_token):
    caplog.set_level(logging.INFO)
    server_params = mcp_server_params(api_base_url, await login_token())
    model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
        AIMessage(content="", usage_metadata=USAGE, tool_calls=[{
            "name": "ask_policy", "args": {"question": "最多能借多久？"}, "id": "policy-call",
        }]),
        AIMessage(content="最多 7 个自然日。"),
        AIMessage(content="你好。"),
    ]))
    async with stdio_client(server_params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        tools = await session.list_tools()
        ask_policy = next(tool for tool in tools.tools if tool.name == "ask_policy")
        assert set(ask_policy.input_schema["properties"]) == {"question"}
        graph = policy_graph.build_graph(session, model)
        config = {"configurable": {"thread_id": "trace-conversation"}}
        result = await graph.ainvoke({"messages": [HumanMessage(content="最多能借多久？")]}, config)
        next_turn = await graph.ainvoke({"messages": [HumanMessage(content="你好")]}, config)

    tool_data = json.loads(result["messages"][-2].content)
    assert tool_data["answer"] == "最多 7 个自然日。(来源：[1])"
    assert tool_data["sources"] == [{"id": 1, "source": "借用规则.md", "section": "第三条 借用期限"}]
    fake_policy_model.assert_called_once()

    logs = model_logs(caplog)
    assert [log["stage"] for log in logs] == ["policy_decision", "policy_qa", "policy_response", "policy_decision"]
    assert {log["trace_id"] for log in logs[:3]} == {result["trace_id"]}
    assert logs[3]["trace_id"] == next_turn["trace_id"] != result["trace_id"]
    assert logs[0]["thread_id"] == logs[2]["thread_id"] == "trace-conversation"
    assert all(log["status"] == "success" and float(log["duration_ms"]) >= 0 for log in logs)
    assert all(logs[1][field] == str(value) and logs[2][field] == "unknown" for field, value in USAGE.items())


@pytest.mark.parametrize("include_devices", [False, True], ids=["policy-only", "mixed-query"])
@pytest.mark.asyncio
async def test_service_desk_keeps_policy_sources(api_base_url, fake_policy_model, login_token, include_devices):
    question = "备用投影仪最多能借多久？"
    tool_calls = [{"name": "ask_policy", "args": {"question": question}, "id": "policy"}]
    if include_devices:
        tool_calls.append({"name": "list_my_devices", "args": {}, "id": "devices"})
    summarizer = AsyncMock(return_value=AIMessage(content="最长借用七天，名下设备为空。"))
    model = SimpleNamespace(
        with_structured_output=lambda schema, include_raw: SimpleNamespace(ainvoke=AsyncMock(return_value={
            "raw": AIMessage(content=""), "parsed": schema(intent="other"), "parsing_error": None,
        })),
        bind_tools=lambda tools: SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(
            content="", tool_calls=tool_calls,
        ))),
        ainvoke=summarizer,
    )

    params = mcp_server_params(api_base_url, await login_token())
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        graph = await service_desk_graph.build_graph(session, "employee", model)
        result = await graph.ainvoke({"messages": [HumanMessage(content=question)]})

    answer = result["messages"][-1].content
    assert "最多 7 个自然日。(来源：[1])" in answer
    assert "[1] 借用规则.md｜第三条 借用期限" in answer
    if include_devices:
        summarizer.assert_awaited_once()
        assert "名下设备为空" in answer
    else:
        summarizer.assert_not_awaited()


def test_policy_references_follow_cited_source_ids():
    sources = [
        {"id": 1, "source": "借用规则.md", "section": "第二条 借用条件"},
        {"id": 2, "source": "借用规则.md", "section": "第三条 借用期限"},
    ]
    answer = service_desk_graph.format_policy_answer({"answer": "最长七天。(来源：[2])", "sources": sources})
    assert "**政策来源**" in answer and "第三条 借用期限" in answer
    assert "第二条 借用条件" not in answer
    reference = service_desk_graph.format_policy_answer({"answer": "资料没有说明续借次数。", "sources": sources})
    assert "**检索参考**" in reference
    assert "**政策来源**" not in reference


@pytest.mark.parametrize("trace_header", [None, "has spaces"])
@pytest.mark.asyncio
async def test_policy_api_assigns_trace_id(trace_header, api_base_url, fake_policy_model, caplog, login_token):
    caplog.set_level(logging.INFO)
    headers = {"Authorization": f"Bearer {await login_token()}"}
    if trace_header is not None:
        headers[TRACE_HEADER] = trace_header
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.post(f"{api_base_url}/policy/qa", headers=headers, json={"question": "最多能借多久？"})
    assert response.status_code == 200
    log, = model_logs(caplog)
    UUID(log["trace_id"])
    assert log["stage"] == "policy_qa"


@pytest.mark.asyncio
async def test_draft_parse_error_preserves_raw_token_usage(caplog):
    caplog.set_level(logging.INFO)
    parse_error = ValueError("无法解析草稿")
    extractor = SimpleNamespace(ainvoke=AsyncMock(return_value={
        "raw": AIMessage(content="", usage_metadata=USAGE),
        "parsed": None,
        "parsing_error": parse_error,
    }))
    llm = SimpleNamespace(with_structured_output=Mock(return_value=extractor))
    decision = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="")))
    graph = policy_draft_graph.build_graph(None, decision, llm, InMemorySaver())
    config = {"configurable": {"thread_id": "draft-observability"}}
    inputs = {"messages": [HumanMessage(content="屏幕黑了")], "trace_id": "draft-trace"}
    with pytest.raises(ValueError, match="无法解析草稿") as error:
        await graph.ainvoke(inputs, config)
    assert error.value is parse_error

    llm.with_structured_output.assert_called_once_with(policy_draft_graph.DraftSchema, include_raw=True)
    decision_log, extract_log = model_logs(caplog)
    assert decision_log["stage"] == "draft_decision" and decision_log["status"] == "success"
    assert extract_log["stage"] == "draft_extract" and extract_log["status"] == "error"
    assert decision_log["trace_id"] == extract_log["trace_id"] == "draft-trace"
    assert all(extract_log[field] == str(value) for field, value in USAGE.items())


def test_policy_provider_failure_is_logged_and_preserved(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    failure = TimeoutError("provider timeout")
    monkeypatch.setattr(policy_qa, "get_llm", lambda: SimpleNamespace(invoke=Mock(side_effect=failure)))
    with pytest.raises(RuntimeError, match="大模型生成失败") as error:
        policy_qa.generate("prompt", trace_id="failed-call")

    assert error.value.__cause__ is failure
    log, = model_logs(caplog)
    assert log["trace_id"] == "failed-call"
    assert log["status"] == "error"
    assert all(log[field] == "unknown" for field in USAGE)
