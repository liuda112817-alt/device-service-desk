import sys
import json
import uuid
import logging
import asyncio
from pathlib import Path
from typing import Optional
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from service_desk.mcp_tools.mcp_policy_client import READ_ONLY_TOOL_NAMES, authenticated_mcp_params
from service_desk.model_observability import observe_model_call
from service_desk.paths import DATA_DIR
from service_desk.rag.policy_qa import get_llm
from service_desk.workflows.repair_submission import human_approval, submit_repair, verify_append_draft

from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.types import Command, Overwrite
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, ToolMessage, AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

logger = logging.getLogger(__name__)

# 扩展 State 结构
class AgentState(MessagesState):
    draft: Optional[dict] # 草稿状态：包含设备号、故障描述、草稿状态
    candidate_devices: Optional[list] # 保存查到的候选设备列表
    submit_data: Optional[dict] # 保存最终确认的要提交的数据
    trace_id: Optional[str] # 贯穿整个报修任务的追踪标识

# 定义用于提取草稿的 Pydantic 模型
class DraftSchema(BaseModel):
    device_id: Optional[str] = Field(None, description="用户选择的设备编号")
    fault_description: Optional[str] = Field(None, description="用户的故障描述，例如：黑屏")

def build_graph(session: ClientSession, llm_with_tools, llm, checkpointer):
    # 提取成功的数据
    # Agent 处理逻辑
    async def call_model(state: AgentState, config: RunnableConfig):
        # RunnableConfig 是 LangChain/LangGraph 框架内置的配置上下文对象
        # 如果之前已经有确认状态的草稿，就不让模型瞎掺和了
        terminal_statuses = {"已确认提交", "已提交", "已取消", "提交结果待确认"}
        if state.get("draft") and state["draft"].get("status") in terminal_statuses:
            logger.info(f"model_execute | 跳过模型调用，因为草稿状态为: {state['draft']['status']}")
            return {}

        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        trace_id = state.get("trace_id") or str(uuid.uuid4())
        with observe_model_call(logger, trace_id=trace_id, stage="draft_decision", thread_id=thread_id) as call:
            call.response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [call.response], "trace_id": trace_id}

    # 工具执行
    async def execute_tools(state: AgentState):
        last_msg = state["messages"][-1]
        tool_msgs = []
        new_candidates = state.get("candidate_devices")

        for tc in last_msg.tool_calls:
            if tc["name"] not in READ_ONLY_TOOL_NAMES:
                tool_msgs.append(ToolMessage(content="当前模型工具流程只允许查询。", tool_call_id=tc["id"]))
                continue
            if tc["name"] == "ask_policy":
                # 如果调用的工具是 ask_policy（政策问答），代码会把 state 里的 trace_id 通过 meta 参数传给 MCP 服务端。
                # 这样 MCP 服务端就能把 X-Trace-ID 塞进 HTTP 请求头，传给 FastAPI，最终在 RAG 的生成日志里也能看到同一个 trace_id。
                # 实现了从 LangGraph -> MCP -> FastAPI 的全链路日志串联。
                result = await session.call_tool(tc["name"], arguments=tc["args"], meta={"trace_id": state["trace_id"]})
            else:
                result = await session.call_tool(tc["name"], arguments=tc["args"])
            is_err = getattr(result, "is_error", getattr(result, "isError", False))
            structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))

            if tc["name"] == "list_my_devices":
                new_candidates = None

            if structured and "result" in structured:
                content = json.dumps(structured["result"], ensure_ascii=False)
                # 如果是查询设备，把结果存进 candidate_devices 供下一轮校验
                if tc["name"] == "list_my_devices" and not is_err:
                    new_candidates = structured["result"]
            else:
                content = "".join([c.text for c in result.content if hasattr(c, "text")])

            tool_msgs.append(ToolMessage(content=content, tool_call_id=tc["id"]))

        return {"messages": tool_msgs, "candidate_devices": new_candidates}

    # 提取并校验草稿
    async def extract_draft(state: AgentState, config: RunnableConfig):
        # 如果已经确认了，就不提取了
        terminal_statuses = {"已确认提交", "已提交", "已取消", "提交结果待确认", "提交失败"}
        if state.get("draft") and state["draft"].get("status") in terminal_statuses:
            logger.info(f"跳过草稿提取，当前状态为: {state['draft']['status']}")
            return {}

        # 用强约束的 LLM 提取当前信息
        prompt = f"""从用户的对话历史中提取报修信息。
        已知候选设备：{state.get('candidate_devices', '无')}
        历史消息：
        {[m.content for m in state['messages'] if m.content]}

        请提取用户明确给出的设备编号（必须是候选设备中的，或者用户明确说的）和故障描述。
        """

        extractor = llm.with_structured_output(DraftSchema, include_raw=True)
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        trace_id = state.get("trace_id") or "unknown"
        with observe_model_call(logger, trace_id=trace_id, stage="draft_extract", thread_id=thread_id) as call:
            output = await extractor.ainvoke(prompt)
            call.response = output["raw"]
            parsing_error = output["parsing_error"]
            if parsing_error is not None:
                raise parsing_error
            extracted = output["parsed"]
            if extracted is None:
                raise RuntimeError("模型未返回可用的报修草稿")

        # 状态合并
        # 这是多轮对话记忆的精华。
        # 假如用户第一轮只说了“黑屏”，这里提取到 fault_desc="黑屏"。
        # 第二轮用户只回了“DEV-004”，本次提取的 fault_desc 为空。
        # 这句代码会从历史草稿 current_draft 中把“黑屏”捞回来，确保信息不丢失。
        current_draft = state.get("draft") or {}
        # 合并信息：先看当前提取的，如果没有再看草稿里存的历史
        device_id = extracted.device_id or current_draft.get("device_id")
        fault_desc = extracted.fault_description or current_draft.get("fault_description")

        # 校验设备合法性
        candidates = state.get("candidate_devices")
        if device_id and candidates is not None:
            valid_ids = [d["device_id"] for d in candidates]
            if device_id not in valid_ids:
                # 不在候选列表中，提示重选并保留故障描述
                msg = (
                    f"设备 {device_id} 不在候选列表中，请从这些设备中选择：{', '.join(valid_ids)}"
                    if valid_ids else "您名下没有可供报修的设备。"
                )
                return {"draft": {"device_id": None, "fault_description": fault_desc, "status": "收集中"}, "messages": [AIMessage(content=msg)]}

        # 有候选，但还缺设备编号时，主动展示列表并追问
        if not device_id and candidates is not None:
            if len(candidates) == 0:
                msg = "您名下没有可供报修的设备。"
                return {"draft": {"status": "收集中"}, "messages": [AIMessage(content=msg)]}

            # 生成设备列表字符串
            device_list_str = "\n".join([f"- {d['device_name']}：{d['device_id']}" for d in candidates])

            msg = f"我为您查到以下设备，请选择需要报修的一台（回复编号即可）：\n{device_list_str}"

            return {
                "draft": {"device_id": None, "fault_description": fault_desc, "status": "收集中"},
                "messages": [AIMessage(content=msg)]
            }

        # 第二轮只收到编号时，由于 fault_desc 已经从 current_draft 继承，此处会直接拼成完整草稿
        # 判断是否齐全
        if device_id and fault_desc and candidates is not None:
            new_draft = {"device_id": device_id, "fault_description": fault_desc, "status": "等待确认"}
        else:
            new_draft = {"device_id": device_id, "fault_description": fault_desc, "status": "收集中"}

        return {"draft": new_draft}

    # CLI 已收齐工单号和故障描述。用共用逻辑核验工单归属和待接单状态。
    async def prepare_append(state: AgentState, config: RunnableConfig):
        return await verify_append_draft(
            state["draft"], config, session=session, logger=logger, trace_id=state.get("trace_id") or "unknown",
        )

    # 路由判断
    def route_input(state: AgentState):
        draft = state.get("draft") or {}
        if draft.get("operation_type") == "append" and draft.get("status") == "待核验工单":
            return "prepare_append"
        if draft.get("status") == "提交结果待确认":
            last_msg = state["messages"][-1]
            if isinstance(last_msg, HumanMessage) and last_msg.content == "重试":
                return "execute_submit"
            return "report_submit_status"
        if draft.get("status") in {"提交失败", "已提交", "已取消"}:
            return "report_submit_status"
        return "agent"

    def route_agent(state: AgentState):
        # 如果草稿已经生成了，直接去确认节点
        if state.get("draft") and state["draft"].get("status") == "等待确认":
            return "approval"

        # 如果有工具调用，走工具节点
        last_msg = state["messages"][-1]
        if last_msg.tool_calls:
            return "tools"

        return "extract"

    def route_extract(state: AgentState):
        draft = state.get("draft") or {}
        if draft.get("status") == "等待确认":
            return "approval"
        elif draft.get("status") == "已确认提交":
            return "execute_submit" #  确认了，去执行写操作
        return END # 信息不齐，回到用户输入

    async def execute_submit(state: AgentState, config: RunnableConfig):
        return await submit_repair(state, config, session=session, logger=logger)

    def report_submit_status(state: AgentState):
        draft = state["draft"]
        status = draft["status"]
        if status == "提交结果待确认":
            message = " 提交结果仍待确认。请回复“重试”，用原提交标识核对结果。"
        elif status == "已提交":
            if draft.get("operation_type") == "append":
                message = f" 工单 {draft['ticket_id']} 的故障已记录，故障编号：{draft['fault_id']}。"
            else:
                message = f" 本次报修已提交，工单编号：{draft['ticket_id']}。"
        else:
            message = f" 本次报修状态：{status}。"
        return {"messages": [AIMessage(content=message)]}

    # 组装图
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", execute_tools)
    workflow.add_node("extract", extract_draft)
    workflow.add_node("prepare_append", prepare_append)
    workflow.add_node("approval", human_approval)
    workflow.add_node("execute_submit", execute_submit)
    workflow.add_node("report_submit_status", report_submit_status)

    workflow.add_conditional_edges(START, route_input, ["agent", "prepare_append", "execute_submit", "report_submit_status"])
    workflow.add_conditional_edges("agent", route_agent, {"tools": "tools",  "extract": "extract", "approval": "approval"})
    workflow.add_edge("tools", "extract")

    # # 草稿准备完后，如果是等待确认，就去 interrupt 节点
    # def route_draft(state: AgentState):
    #     if state.get("draft") and state["draft"].get("status") == "等待确认":
    #         return "approval"
    #     return END

    workflow.add_conditional_edges("extract", route_extract, {"approval": "approval", END: END})
    workflow.add_conditional_edges("prepare_append", route_extract, {"approval": "approval", END: END})
    # workflow.add_edge("approval", END)
    workflow.add_conditional_edges("approval", route_extract,  {"approval": "approval", "execute_submit": "execute_submit", END: END})
    workflow.add_edge("execute_submit", END)
    workflow.add_edge("report_submit_status", END)

    return workflow.compile(checkpointer=checkpointer)

async def read_console_input(prompt: str) -> str:
    # 用线程读取输入：同步的 input() 会阻塞整个事件循环，导致 MCP 收发、SQLite 读写全部停摆。
    if sys.stdin is not None:
        try:
            return (await asyncio.to_thread(input, prompt)).strip()
        except EOFError:
            pass
    print("\n 当前进程没有可用的输入。请在运行报修脚本的终端中输入。", flush=True)
    return ""


async def read_approval_command(draft: dict) -> Command | None:
    print("\n⏸ 触发确认，请人工审查：")
    if draft.get("operation_type") == "append":
        print(f"   工单编号: {draft['ticket_id']}")
        prompt = " 请输入指令（确认/取消，或回车退出）："
    else:
        print(f"   设备: {draft['device_id']}")
        prompt = " 请输入指令（确认/取消/换成 DEV-XXX，或回车退出）："
    print(f"   描述: {draft['fault_description']}")
    decision = await read_console_input(prompt)
    return Command(resume=decision) if decision else None


async def run_conversation(app, config, inputs):
    """辅助函数，处理每一轮输入和可能的打断恢复"""
    current_inputs = inputs

    while True:
        pending_draft = None

        async for event in app.astream(current_inputs, config=config):
            # 1. 打印各个节点的输出
            for node, state in event.items():
                if node == "agent" and "messages" in state:
                    msg = state["messages"][-1]
                    if isinstance(msg, AIMessage) and msg.content:
                        print(f" 助手: {msg.content}")
                elif node == "extract" and "messages" in state:
                    msg = state["messages"][-1]
                    if isinstance(msg, AIMessage):
                        print(f" 助手: {msg.content}")
                elif node == "extract" and state.get("draft"):
                    draft = state["draft"]
                    print(f" [当前草稿状态: {draft['status']}] 设备: {draft.get('device_id')}, 描述: {draft.get('fault_description')}")
                elif node in {"prepare_append", "approval", "execute_submit", "report_submit_status"} and "messages" in state:
                    msg = state["messages"][-1]
                    if isinstance(msg, AIMessage):
                        print(f" 系统: {msg.content}")

            if "__interrupt__" in event:
                pending_draft = event["__interrupt__"][0].value

        # 一次流式调用结束后再等待用户输入或恢复图。
        if pending_draft is None:
            return
        current_inputs = await read_approval_command(pending_draft)
        if current_inputs is None:
            return


async def main(*, checkpoint_path: Path = DATA_DIR / "repair_checkpoints.sqlite"):
    authenticated = await authenticated_mcp_params()
    if authenticated is None:
        return
    employee_id, server_params = authenticated

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # 打开 AsyncSqliteSaver 上下文
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
        async with stdio_client(server_params) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()

                # 获取工具
                tools_res = await session.list_tools()
                lc_tools = []
                for t in tools_res.tools:
                    if t.name not in READ_ONLY_TOOL_NAMES:
                        continue
                    lc_tools.append({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": getattr(t, "input_schema", getattr(t, "inputSchema", {}))
                        }
                    })

                llm = get_llm()
                llm_with_tools = llm.bind_tools(lc_tools)

                app = build_graph(session, llm_with_tools, llm, checkpointer)

                config = {"configurable": {"thread_id": f"session_{employee_id}"}}

                # ==========================================
                # 启动时先检查是否有没有完成的任务
                # =========================================
                state_info = await app.aget_state(config)
                draft = state_info.values.get("draft") if state_info.values else None
                if state_info.interrupts:
                    # 场景一：草稿恢复
                    print("\n [系统重启] 检测到未完成的报修草稿！")
                    command = await read_approval_command(state_info.interrupts[0].value)
                    if command is not None:
                        await run_conversation(app, config, command)
                    return  # 恢复处理完毕，退出 main
                if draft and draft.get("status") == "提交结果待确认":
                    # 场景二：提交结果待确认
                    print("\n [系统重启] 检测到上次提交未收到回执！")
                else:
                    action = await read_console_input(" 请选择操作（新建/补充，或回车退出）：")
                    if not action:
                        return

                    new_task = {"trace_id": str(uuid.uuid4()), "draft": None, "submit_data": None, "candidate_devices": None}
                    if action == "补充":
                        ticket_id = await read_console_input(" 请输入本人工单编号（或回车退出）：")
                        if not ticket_id:
                            return
                        description = await read_console_input(" 请输入要补充的故障描述（或回车退出）：")
                        if not description:
                            return
                        new_task["draft"] = {
                            "operation_type": "append",
                            "ticket_id": ticket_id,
                            "fault_description": description,
                            "status": "待核验工单",
                        }
                        new_task["messages"] = Overwrite([HumanMessage(content=f"给工单 {ticket_id} 补充故障：{description}")])
                        await run_conversation(app, config, new_task)
                    elif action == "新建":
                        while True:
                            description = await read_console_input(" 请输入故障描述（最多 500 字符，回车退出）：")
                            if not description:
                                return
                            if len(description) <= 500:
                                break
                            print(" 故障描述不能超过 500 字符，请重新输入。")

                        new_task["messages"] = Overwrite([
                            SystemMessage(content=(
                                "员工正在新建报修。收到故障描述后先调用 list_my_devices 查询本人设备。"
                                "设备编号以员工明确选择的为准。"
                            )),
                            HumanMessage(content=description),
                        ])
                        await run_conversation(app, config, new_task)

                        while True:
                            values = (await app.aget_state(config)).values
                            if (values.get("draft") or {}).get("status") != "收集中":
                                break
                            candidates = values.get("candidate_devices")
                            if candidates is None:
                                print(" 未能查询本人设备，请重新登录或稍后再试。")
                                break
                            if not candidates:
                                break
                            choice = await read_console_input(" 请选择要报修的设备编号（或回车退出）：")
                            if not choice:
                                return
                            device_ids = {device["device_id"] for device in candidates}
                            device_id = choice if choice in device_ids else choice.upper()
                            if device_id not in device_ids:
                                print(" 该编号不在本人设备列表中，请重新选择。")
                                continue
                            await run_conversation(app, config, {"messages": [HumanMessage(content=device_id)]})
                    else:
                        print(" 请输入“新建”或“补充”。")
                        return

                state_info = await app.aget_state(config)
                while (state_info.values.get("draft") or {}).get("status") == "提交结果待确认":
                    user_input = await read_console_input(" 提交结果待确认（重试／回车退出）：")
                    if not user_input:
                        break
                    await run_conversation(app, config, {"messages": [HumanMessage(content=user_input)]})
                    state_info = await app.aget_state(config)

if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
    logger.setLevel(logging.INFO)
    asyncio.run(main())
