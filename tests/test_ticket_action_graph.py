from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from service_desk.mcp_tools.mcp_policy_client import mcp_server_params
from service_desk.workflows import service_desk_graph


class ScriptedModel:
    """固定模型输出，实际走图、MCP、FastAPI 与数据库。"""

    intents = {
        "新建报修": "create_ticket",
        "补充故障": "append_fault",
        "接单": "claim_ticket",
        "提交维修结果": "resolve_ticket",
        "验收通过": "accept_ticket",
        "验收退回": "reject_ticket",
    }

    def bind_tools(self, tools):
        names = {tool["function"]["name"] for tool in tools}
        assert names.isdisjoint({*self.intents.values(), "create_repair_ticket", "append_repair_fault"})

        async def decide(messages):
            name = {
                "查待接单池": "list_pending_tickets",
                "查我的待处理工单": "list_assigned_tickets",
            }.get(messages[-1].content)
            if name:
                return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": name}])
            return AIMessage(content="只读答复")

        return SimpleNamespace(ainvoke=decide)

    async def ainvoke(self, messages):
        return AIMessage(content=messages[-1].content)

    def with_structured_output(self, schema, *, include_raw):
        assert include_raw

        async def extract(prompt):
            text = prompt.splitlines()[-1].removeprefix("用户消息：")
            action, _, details = text.partition("｜")
            target, _, description = details.partition("｜")
            if schema is service_desk_graph.IntentSchema:
                intent = "fault_only" if text == "显示器屏幕闪烁" else self.intents.get(action, "other")
                values = {"intent": intent}
            elif schema is service_desk_graph.DraftSchema:
                values = {"fault_description": description}
                values["device_id" if action == "新建报修" else "ticket_id"] = target
            else:
                values = {"ticket_id": target}
                if action == "提交维修结果":
                    values["resolution"] = description
                elif action == "验收退回":
                    values["reject_reason"] = description
                elif action == "维修结果":
                    values = {"resolution": details}
            return {"raw": AIMessage(content=""), "parsed": schema(**values), "parsing_error": None}

        return SimpleNamespace(ainvoke=extract)


class Conversation:
    def __init__(self, graph, user_id, session):
        self.graph = graph
        self.session = session
        self.config = {"configurable": {"thread_id": user_id}}

    async def say(self, text):
        return await self.graph.ainvoke({"messages": [HumanMessage(content=text)]}, config=self.config)

    async def resume(self, text="确认"):
        return await self.graph.ainvoke(Command(resume=text), config=self.config)

    async def preview(self):
        state = await self.graph.aget_state(self.config)
        return state.interrupts[0].value if state.interrupts else None


@pytest.mark.asyncio
async def test_ticket_actions_end_to_end(api_base_url, repair_database, login_token):
    # 工单和账号由现有隔离库 fixture 清理。两个维修员与两个员工使用各自的真实登录凭证。
    for technician_id in ("T001", "T002"):
        repair_database(
            """INSERT INTO users (user_id, username, password_hash, role)
               SELECT %s, %s, password_hash, 'technician' FROM users WHERE user_id = 'U001'""",
            (technician_id, technician_id),
        )
    repair_database("INSERT INTO devices VALUES ('DEV-001', '显示器', 'U001')")

    async with AsyncExitStack() as stack:
        async def connect(user_id, role):
            params = mcp_server_params(api_base_url, await login_token(user_id))
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            graph = await service_desk_graph.build_graph(session, role, ScriptedModel(), checkpointer=InMemorySaver())
            return Conversation(graph, user_id, session)

        employee = await connect("U001", "employee")
        outsider = await connect("U002", "employee")
        technician = await connect("T001", "technician")
        other_technician = await connect("T002", "technician")

        await employee.say("新建报修｜DEV-001｜黑屏")
        created = await employee.resume()
        ticket_id = created["draft"]["ticket_id"]

        def fetch_ticket():
            return repair_database(
                "SELECT status, assignee_id, resolution, reject_reason FROM repair_tickets WHERE ticket_id = %s",
                (ticket_id,),
            )[0]

        # 新故障描述需要显式选择原单。此时仍未写入，选补充后展示原单草稿。
        choice = await employee.say("显示器屏幕闪烁")
        assert choice["draft"]["status"] == "待选择报修方式"
        assert ticket_id in choice["messages"][-1].content
        await employee.say("补充故障")
        assert (await employee.preview())["operation_type"] == "append"
        assert (await employee.preview())["fault_description"] == "显示器屏幕闪烁"
        assert (await employee.resume())["draft"]["fault_id"]
        assert repair_database(
            "SELECT count(*) FROM repair_ticket_faults WHERE ticket_id = %s", (ticket_id,),
        ) == [(2,)]

        # 模型选了新建时，预览前也要挡住重复建单并给出原工单编号。
        duplicate_draft = await employee.say("新建报修｜DEV-001｜电源灯也不亮")
        assert duplicate_draft["draft"]["status"] == "待选择报修方式"
        assert ticket_id in duplicate_draft["messages"][-1].content
        assert await employee.preview() is None
        await employee.say("取消")

        # 并发或直接调用可能跳过预览，数据库冲突经 FastAPI 和 MCP 返回明确的工具错误。
        duplicate_call = await employee.session.call_tool("create_repair_ticket", arguments={
            "device_id": "DEV-001", "fault_description": "电源灯也不亮", "request_id": "duplicate-proof",
        })
        assert duplicate_call.is_error
        assert "已有一张未关闭的工单" in duplicate_call.content[0].text
        assert repair_database("SELECT count(*) FROM repair_tickets WHERE device_id = 'DEV-001'") == [(1,)]

        denied = await employee.say(f"接单｜{ticket_id}")
        assert "无权" in denied["messages"][-1].content
        assert await employee.preview() is None
        assert ticket_id in (await technician.say("查待接单池"))["messages"][-1].content

        await technician.say("接单")
        await technician.say(ticket_id)
        assert (await technician.preview())["ticket_id"] == ticket_id
        await technician.resume("取消")
        assert fetch_ticket()[:2] == ("pending", None)

        await technician.say(f"接单｜{ticket_id}")
        await other_technician.say(f"接单｜{ticket_id}")
        assert fetch_ticket()[:2] == ("pending", None)
        assert (await technician.resume())["draft"]["status"] == "已提交"
        conflict = await other_technician.resume()
        assert conflict["draft"]["status"] == "操作失败" and "待接单" in conflict["messages"][-1].content
        assert fetch_ticket()[:2] == ("in_progress", "T001")
        assert ticket_id not in (await other_technician.say("查待接单池"))["messages"][-1].content
        assert ticket_id in (await technician.say("查我的待处理工单"))["messages"][-1].content

        await other_technician.say(f"提交维修结果｜{ticket_id}｜不应写入")
        assert await other_technician.preview() is None
        await technician.say(f"提交维修结果｜{ticket_id}")
        assert await technician.preview() is None
        await technician.say("维修结果｜更换了电源线")
        assert (await technician.preview())["resolution"] == "更换了电源线"
        assert fetch_ticket()[2] is None
        await technician.resume()
        assert fetch_ticket()[:3] == ("awaiting_acceptance", "T001", "更换了电源线")

        await outsider.say(f"验收通过｜{ticket_id}")
        assert await outsider.preview() is None
        await employee.say(f"验收退回｜{ticket_id}｜仍会间歇黑屏")
        preview = await employee.preview()
        assert "更换了电源线" in service_desk_graph.ticket_action_preview(preview)
        assert fetch_ticket()[0] == "awaiting_acceptance"
        await employee.resume()
        assert fetch_ticket() == ("in_progress", "T001", "更换了电源线", "仍会间歇黑屏")

        await technician.say(f"提交维修结果｜{ticket_id}｜更换适配器并复测")
        assert (await technician.preview())["ticket"]["reject_reason"] == "仍会间歇黑屏"
        await technician.resume()
        await employee.say(f"验收通过｜{ticket_id}")
        assert fetch_ticket()[0] == "awaiting_acceptance"
        await employee.resume()
        assert fetch_ticket()[:3] == ("closed", "T001", "更换适配器并复测")


@pytest.mark.asyncio
async def test_claim_without_receipt_uses_read_only_reconciliation():
    queue = SimpleNamespace(name="list_pending_tickets", description="", input_schema={"type": "object"})
    session = SimpleNamespace(
        list_tools=AsyncMock(return_value=SimpleNamespace(tools=[queue])),
        call_tool=AsyncMock(side_effect=[
            SimpleNamespace(
                is_error=False, structured_content={"result": [{"ticket_id": "T1", "status": "pending"}]},
            ),
            SimpleNamespace(is_error=False, structured_content={"submission_outcome": "unknown"}),
        ]),
    )
    graph = await service_desk_graph.build_graph(session, "technician", ScriptedModel(), checkpointer=InMemorySaver())
    conversation = Conversation(graph, "technician", session)
    await conversation.say("接单｜T1")
    uncertain = await conversation.resume()
    assert uncertain["draft"]["status"] == "结果待核对"
    reply = await conversation.say("重试")
    assert "我的待处理工单" in reply["messages"][-1].content
    assert session.call_tool.await_count == 2
