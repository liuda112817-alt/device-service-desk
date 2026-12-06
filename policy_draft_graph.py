import os
import re
import sys
import json
import uuid
import time
import logging
import asyncio
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from mcp_policy_client import READ_ONLY_TOOL_NAMES
from model_observability import observe_model_call
from policy_qa import get_llm

from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.types import Command, Overwrite, interrupt
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, ToolMessage, AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
SUBMISSION_TOOLS = {
    "create": ("create_repair_ticket", "device_id"),
    "append": ("append_repair_fault", "ticket_id"),
}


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
    def tool_payload(result):
        structured = getattr(result, "structured_content", getattr(result, "structuredContent", None)) or {}
        return structured.get("result", structured)

    # 提取失败的错误
    def tool_error_text(result):
        return "\n".join(part.text for part in result.content if hasattr(part, "text"))

    # Agent 处理逻辑
    async def call_model(state: AgentState, config: RunnableConfig):
        # 如果之前已经有确认状态的草稿，就不让模型瞎掺和了
        if state.get("draft") and state["draft"].get("status") in ["草稿已确认", "已取消"]:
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
        if state.get("draft") and state["draft"].get("status") in ["草稿已确认", "已取消"]:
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

    async def prepare_append(state: AgentState, config: RunnableConfig):
        draft = state["draft"].copy()
        ticket_id = draft["ticket_id"].strip()
        description = draft["fault_description"].strip()

        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        trace_id = state.get("trace_id") or "unknown"

        if not 1 <= len(ticket_id) <= 50 or not 1 <= len(description) <= 500:
            message = "请输入有效工单编号（最多 50 字符）和故障描述（最多 500 字符）。"
        else:
            arguments = {"ticket_id": ticket_id}
            verify_status = "unknown"
            start_time = time.perf_counter()
            try:
                try:
                    result = await session.call_tool("get_ticket_status", arguments=arguments)
                finally:
                    duration_ms = (time.perf_counter() - start_time) * 1000
                if result.is_error:
                    message = tool_error_text(result) or "无法查询该工单。"
                    verify_status = "error"
                else:
                    ticket = tool_payload(result)
                    if not isinstance(ticket, dict) or ticket.get("ticket_id") != ticket_id:
                        message = "无法核验指定的工单。"
                        verify_status = "invalid"
                    elif ticket.get("status") == "closed":
                        message = "工单已关闭，不能继续补充故障。"
                        verify_status = "closed"
                    elif ticket.get("status") == "pending":
                        draft.update(ticket_id=ticket_id, fault_description=description, status="等待确认")
                        verify_status = "pending"
                        return {"draft": draft}
                    else:
                        message = "无法确认工单处于待处理状态。"
                        verify_status = "invalid_status"
            except Exception:
                message = "查询工单失败，请稍后重试。"
                verify_status = "exception"
            finally:
                logger.info(
                    "query_execute | trace_id=%s | thread_id=%s | ticket_id=%s | result=%s | duration_ms=%.2f",
                    trace_id, thread_id, ticket_id, verify_status, duration_ms,
                )

        draft["status"] = "提交失败"
        return {"draft": draft, "messages": [AIMessage(content=message)]}


    # 人工确认
    async def human_approval(state: AgentState):
        draft = state.get("draft")
        if not draft or draft.get("status") != "等待确认":
            return {}
        
        # 图会在这里冻结，把草稿推给外部
        # 当外部用 Command(resume=...) 恢复时，user_decision 会接收到传入的值
        user_decision = interrupt(draft).strip()

        new_draft = draft.copy()
        new_submit_data = state.get("submit_data") # 继承历史
        operation_type = draft.get("operation_type", "create")
        _, target_field = SUBMISSION_TOOLS[operation_type]

        if user_decision == "确认":
            new_draft["status"] = "已确认提交"
            # 同一份已确认数据沿用原提交标识。
            if (
                not new_submit_data
                or new_submit_data.get("operation_type", "create") != operation_type
                or new_submit_data.get(target_field) != draft[target_field]
                or new_submit_data.get("fault_description") != draft["fault_description"]
            ):
                new_submit_data = {
                    "operation_type": operation_type,
                    target_field: draft[target_field],
                    "fault_description": draft["fault_description"],
                    "request_id": str(uuid.uuid4()) # 生成唯一标识
                }

            msg_content = " 草稿已确认，正在补充故障。" if operation_type == "append" else " 草稿已确认，正在为您提交工单..."
        elif user_decision == "取消":
            new_draft["status"] = "已取消"
            msg_content = " 已取消本次故障补充。" if operation_type == "append" else " 已取消本次报修。"
        elif operation_type == "append":
            msg_content = " 请回复“确认”或“取消”。"
        else:
            match = re.fullmatch(r"换成\s*(DEV-\d+)", user_decision, flags=re.IGNORECASE)
            if match:
                new_device_id = match.group(1).upper()
                candidates = state.get("candidate_devices", [])
                valid_ids = [d["device_id"] for d in candidates]

                if new_device_id in valid_ids:
                    # 校验通过：更新设备号，保留故障描述，状态保持等待确认
                    new_draft["device_id"] = new_device_id
                    new_draft["status"] = "等待确认"
                    msg_content = f" 已为您将设备更换为 {new_device_id}，故障描述保持为“{new_draft['fault_description']}”，请再次确认。"
                else:
                    # 校验失败：保留原草稿，提示重选
                    msg_content = f" 设备 {new_device_id} 不在候选列表中，请重新输入正确的设备编号。"
            else:
                msg_content = " 无法识别您的修改指令，请回复“确认”、“取消”或“换成 DEV-XXX”。"
        
        return {"draft": new_draft, "submit_data": new_submit_data, "messages": [AIMessage(content=msg_content)]}
    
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
    
    # 执行提交（这个节点直接调用 MCP 工具，不经过大模型）
    async def execute_submit(state: AgentState, config: RunnableConfig):
        data = state.get("submit_data") or {}
        draft = (state.get("draft") or {}).copy()
        operation_type = draft.get("operation_type", "create")
        tool_name, target_field = SUBMISSION_TOOLS[operation_type]
        if (
            draft.get("status") not in {"已确认提交", "提交结果待确认"}
            or data.get("operation_type", "create") != operation_type
            or not data.get("request_id")
            or not draft.get(target_field)
            or data.get(target_field) != draft[target_field]
            or not draft.get("fault_description")
            or data.get("fault_description") != draft["fault_description"]
        ):
            return {"messages": [AIMessage(content=" 系统异常：缺少已确认的提交数据。")]}
        
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        request_id = data["request_id"]
        trace_id = state.get("trace_id") or "unknown"
        arguments = {
            target_field: data[target_field],
            "fault_description": data["fault_description"],
            "request_id": request_id,
        }

        draft["status"] = "提交结果待确认"

        try:
            start_time = time.perf_counter()
            try:
                result = await session.call_tool(tool_name, arguments=arguments)
            finally:
                duration_ms = (time.perf_counter() - start_time) * 1000

            is_error = getattr(result, "is_error", getattr(result, "isError", False))

            if is_error:
                err_text = tool_error_text(result)
                draft["status"] = "提交失败"
                return {"draft": draft, "messages": [AIMessage(content=f" 提交失败：{err_text}")]}
            
            # 提取成功结果
            receipt = tool_payload(result)
            message = "未收到完整的工单回执。"
            if isinstance(receipt, dict):
                ticket_id = receipt.get("ticket_id")
                if operation_type == "append":
                    fault_id = receipt.get("fault_id")
                    added = receipt.get("added")
                    if ticket_id == data["ticket_id"] and fault_id and isinstance(added, bool):
                        draft.update(status="已提交", fault_id=fault_id, added=added)
                        outcome = "补充故障成功" if added else "该故障已记录"
                        return {"draft": draft, "messages": [AIMessage(content=(
                            f" {outcome}。\n工单编号：{ticket_id}\n故障编号：{fault_id}"
                        ))]}
                elif ticket_id and receipt.get("status"):
                    draft.update(status="已提交", ticket_id=ticket_id)
                    return {"draft": draft, "messages": [AIMessage(content=(
                        f" 报修工单提交成功！\n工单编号：{ticket_id}\n当前状态：{receipt['status']}"
                    ))]}
                message = receipt.get("detail") or message
        except Exception as e:
            draft["status"] = "提交结果待确认"
            message = str(e) or "未收到工单回执。"
        finally:
            logger.info(
                "submit_execute | trace_id=%s | thread_id=%s | request_id=%s | operation_type=%s | status=%s | duration_ms=%.2f",
                trace_id, thread_id, request_id, operation_type, draft["status"], duration_ms,
            )

        return {"draft": draft, "messages": [AIMessage(content=(
            f" 提交结果待确认：{message}\n请回复“重试”，用原提交标识核对结果。"
        ))]}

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

def read_console_input(prompt: str) -> str:
    if sys.stdin is not None:
        try:
            return input(prompt).strip()
        except EOFError:
            pass
    print("\n 当前进程没有可用的输入。请在运行报修脚本的终端中输入。", flush=True)
    return ""


def read_approval_command(draft: dict) -> Command | None:
    print("\n⏸ 触发确认，请人工审查：")
    if draft.get("operation_type") == "append":
        print(f"   工单编号: {draft['ticket_id']}")
        prompt = " 请输入指令（确认/取消，或回车退出）："
    else:
        print(f"   设备: {draft['device_id']}")
        prompt = " 请输入指令（确认/取消/换成 DEV-XXX，或回车退出）："
    print(f"   描述: {draft['fault_description']}")
    decision = read_console_input(prompt)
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
        current_inputs = read_approval_command(pending_draft)
        if current_inputs is None:
            return


async def main():
    load_dotenv(PROJECT_DIR / ".env")
    api_token = os.getenv("MCP_API_TOKEN", "")
    employee_token = re.fullmatch(r"dev-token-(u\d+)", api_token)
    if employee_token is None:
        print(" 请配置当前测试员工的 MCP_API_TOKEN。", flush=True)
        return
    employee_id = employee_token.group(1).upper()

    # 数据库存储路径
    db_path = PROJECT_DIR / "data" / "repair_checkpoints.sqlite"
    db_path.parent.mkdir(exist_ok=True)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(PROJECT_DIR / "mcp_policy_server.py")],
        cwd=str(PROJECT_DIR),
        env={**os.environ, "MCP_TEST_DROP_WRITE_RECEIPT": os.getenv("MCP_TEST_DROP_WRITE_RECEIPT", "0")},
    )

    # 打开 AsyncSqliteSaver 上下文
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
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
                    command = read_approval_command(state_info.interrupts[0].value)
                    if command is not None:
                        await run_conversation(app, config, command)
                    return  # 恢复处理完毕，退出 main
                if draft and draft.get("status") == "提交结果待确认":
                    # 场景二：提交结果待确认
                    print("\n [系统重启] 检测到上次提交未收到回执！")
                else:
                    action = read_console_input(" 请选择操作（新建/补充，或回车退出）：")
                    if not action:
                        return

                    new_task = {"trace_id": str(uuid.uuid4()), "draft": None, "submit_data": None, "candidate_devices": None}
                    if action == "补充":
                        ticket_id = read_console_input(" 请输入本人工单编号（或回车退出）：")
                        if not ticket_id:
                            return
                        description = read_console_input(" 请输入要补充的故障描述（或回车退出）：")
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
                        text = "我的显示器黑屏了，帮我报修"
                        print(f" 用户: {text}")
                        new_task["messages"] = Overwrite([HumanMessage(content=text)])
                        await run_conversation(app, config, new_task)
                        device_id = read_console_input(" 请选择要报修的设备编号（或回车退出）：").upper()
                        if not device_id:
                            return
                        await run_conversation(app, config, {"messages": [HumanMessage(content=device_id)]})
                    else:
                        print(" 请输入“新建”或“补充”。")
                        return

                state_info = await app.aget_state(config)
                while (state_info.values.get("draft") or {}).get("status") == "提交结果待确认":
                    user_input = read_console_input(" 提交结果待确认（重试／回车退出）：")
                    if not user_input:
                        break
                    await run_conversation(app, config, {"messages": [HumanMessage(content=user_input)]})
                    state_info = await app.aget_state(config)

if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
    logger.setLevel(logging.INFO)
    asyncio.run(main())