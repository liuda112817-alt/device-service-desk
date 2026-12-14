from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from service_desk.workflows import service_desk_graph


async def build_append_graph(extractions, tool_results):
    status_tool = SimpleNamespace(name="get_ticket_status", description="", input_schema={"type": "object"})
    session = SimpleNamespace(
        list_tools=AsyncMock(return_value=SimpleNamespace(tools=[status_tool])),
        call_tool=AsyncMock(side_effect=tool_results),
    )
    extractor = AsyncMock(side_effect=[
        service_desk_graph.IntentSchema(intent="append_fault"),
        *(service_desk_graph.DraftSchema(**fields) for fields in extractions),
    ])

    async def extract(prompt):
        return {"raw": AIMessage(content=""), "parsed": await extractor(prompt), "parsing_error": None}

    read_only = AsyncMock(return_value=AIMessage(content="只读分支"))
    model = SimpleNamespace(
        bind_tools=lambda tools: SimpleNamespace(ainvoke=read_only),
        with_structured_output=lambda schema, include_raw: SimpleNamespace(ainvoke=extract),
    )
    graph = await service_desk_graph.build_graph(session, "employee", model, checkpointer=InMemorySaver())
    return graph, session.call_tool, read_only


@pytest.mark.asyncio
async def test_append_intent_keeps_description_until_confirmation():
    """覆盖主图的补充故障分流、多轮草稿和确认后的写入。"""
    description = "电源灯也不亮"
    graph, call_tool, read_only = await build_append_graph(
        [{"fault_description": description}, {"ticket_id": "T001"}],
        [
            SimpleNamespace(is_error=False, structured_content={"ticket_id": "T001", "status": "pending"}),
            SimpleNamespace(
                is_error=False,
                structured_content={"ticket_id": "T001", "fault_id": "F001", "added": True},
            ),
        ],
    )
    config = {"configurable": {"thread_id": "append-regression"}}
    partial = await graph.ainvoke({
        "messages": [HumanMessage(content=f"给我的工单补充一下，{description}")],
    }, config=config)
    assert partial["draft"]["fault_description"] == description
    assert "工单编号" in partial["messages"][-1].content
    call_tool.assert_not_awaited()

    await graph.ainvoke({"messages": [HumanMessage(content="T001")]}, config=config)
    paused = await graph.aget_state(config)
    assert paused.interrupts[0].value == {
        "operation_type": "append", "status": "等待确认", "ticket_id": "T001", "fault_description": description,
    }
    call_tool.assert_awaited_once_with("get_ticket_status", arguments={"ticket_id": "T001"})

    submitted = await graph.ainvoke(Command(resume="确认"), config=config)
    assert submitted["draft"]["fault_id"] == "F001"
    assert submitted["draft"]["status"] == "已提交"
    assert call_tool.await_count == 2
    call_tool.assert_awaited_with("append_repair_fault", arguments={
        "ticket_id": "T001",
        "fault_description": description,
        "request_id": submitted["submit_data"]["request_id"],
    })
    read_only.assert_not_awaited()


@pytest.mark.parametrize(("field", "invalid_value", "prompt"), [
    ("ticket_id", "x" * 51, "工单编号最多"),
    ("fault_description", "故障" * 251, "故障描述最多"),
])
@pytest.mark.asyncio
async def test_append_correction_preserves_valid_field(field, invalid_value, prompt):
    """超长输入可在原草稿中更正，有效字段和同一次报修的 trace_id 保留。"""
    valid_fields = {"ticket_id": "T001", "fault_description": "电源灯也不亮"}
    graph, call_tool, read_only = await build_append_graph(
        [{**valid_fields, field: invalid_value}, {field: valid_fields[field]}],
        [SimpleNamespace(is_error=False, structured_content={"ticket_id": "T001", "status": "pending"})],
    )
    config = {"configurable": {"thread_id": "append-correction"}}
    partial = await graph.ainvoke({
        "messages": [HumanMessage(content="我要补充故障，请使用这些信息")],
    }, config=config)
    assert partial["draft"]["status"] == "收集中"
    assert partial["draft"][field] is None
    assert prompt in partial["messages"][-1].content
    call_tool.assert_not_awaited()

    corrected = await graph.ainvoke({"messages": [HumanMessage(content=valid_fields[field])]}, config=config)
    paused = await graph.aget_state(config)
    assert paused.interrupts[0].value == {"operation_type": "append", "status": "等待确认", **valid_fields}
    assert corrected["trace_id"] == partial["trace_id"]
    call_tool.assert_awaited_once_with("get_ticket_status", arguments={"ticket_id": "T001"})
    read_only.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_create_allows_reading_and_leaving_retry_without_changing_request():
    graph, call_tool, read_only = await build_append_graph(
        [{"ticket_id": "T001", "fault_description": "显示器闪烁"}],
        [
            SimpleNamespace(
                is_error=False, structured_content={"submission_outcome": "unknown", "detail": "响应超时"},
            ),
            SimpleNamespace(is_error=False, structured_content={"ticket_id": "T001", "status": "pending"}),
        ],
    )
    config = {"configurable": {"thread_id": "unknown-repair"}}
    snapshot = {
        "operation_type": "create", "device_id": "DEV-001", "fault_description": "显示器闪烁",
        "request_id": "original-request",
    }
    uncertain = await graph.ainvoke({
        "messages": [HumanMessage(content="重试")],
        "trace_id": "original-trace",
        "submit_data": snapshot,
        "draft": {**snapshot, "status": "提交结果待确认"},
    }, config=config)
    assert uncertain["draft"]["status"] == "提交结果待确认"
    assert "停止重试" in uncertain["messages"][-1].content
    call_tool.assert_awaited_once_with("create_repair_ticket", arguments={
        "device_id": "DEV-001", "fault_description": "显示器闪烁", "request_id": "original-request",
    })

    looked_up = await graph.ainvoke({"messages": [HumanMessage(content="查我的报修")]}, config=config)
    assert looked_up["submit_data"] == snapshot
    read_only.assert_awaited_once()
    stopped = await graph.ainvoke({"messages": [HumanMessage(content="停止重试")]}, config=config)
    assert stopped["draft"]["status"] == "已停止重试"
    assert call_tool.await_count == 1

    await graph.ainvoke({"messages": [HumanMessage(content="给工单 T001 补充显示器闪烁")]}, config=config)
    paused = await graph.aget_state(config)
    assert paused.interrupts[0].value["operation_type"] == "append"
    assert paused.values["submit_data"] is None
    assert call_tool.await_count == 2
