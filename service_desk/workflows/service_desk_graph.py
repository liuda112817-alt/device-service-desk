""" 按登录角色编排设备服务台的对话工具。
    整体架构：
    START
      │
      ▼
   route_turn（全局路由枢纽，按优先级分流）
      │
      ├─→ agent → tools → respond → END             只读查询分支
      │
      ├─→ prepare_draft → approval → submit → END   新建报修分支
      │
      ├─→ prepare_append → approval → submit → END  补充故障分支
      │
      └─→ prepare_ticket_action → approval → submit → END  工单流转分支
                                                   （接单/维修/验收/退回）

    核心设计：
    1.所有"写操作"都走 prepare_xxx → approval → submit 三段式，
      其中 approval 和 submit 是共用节点，靠 operation_type 分派。
    2.角色工具白名单做隔离（模型看不到越权工具），
      执行层和写入层再各做一次权限校验，三层防御。
    3.draft（可变草稿）和 submit_data（冻结快照）分离，
      提交只读 submit_data，保证"用户看到什么就提交什么"。
    4.报修类有幂等 request_id 可以重试；
      工单流转类靠状态条件 UPDATE 保证并发安全，
      重试无意义，只给核对提示。
"""

import asyncio
import json
import logging
import re
import sys
from pathlib import Path
from typing import Literal, NotRequired
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

# 支持 IDE 直接运行当前文件。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from service_desk.mcp_tools.api_session import open_api_session
from service_desk.mcp_tools.mcp_policy_client import mcp_server_params
from service_desk.model_observability import observe_model_call
from service_desk.rag.policy_qa import get_llm
from service_desk.workflows.repair_submission import (
    MAX_FAULT_DESCRIPTION_LENGTH,
    MAX_TICKET_ID_LENGTH,
    human_approval,
    submit_repair,
    tool_error_text,
    tool_payload,
    verify_append_draft,
)
from service_desk.workflows.ticket_actions import (
    TICKET_ACTIONS,
    action_update,
    approve_ticket_action,
    preview_ticket_action,
    reconciliation_hint,
    submit_ticket_action,
    ticket_action_preview,
)

logger = logging.getLogger(__name__)

# 角色工具白名单。
# 构图时按角色筛选工具，执行节点用同一份名单检查模型发起的调用。
# FastAPI 通过登录会话继续校验角色和工单归属。
ROLE_READ_ONLY_TOOLS = {
    # 员工可以查政策、本人设备、本人报修、工单状态和故障详情。
    "employee": frozenset({
        "ask_policy", "list_my_devices", "list_my_tickets", "get_ticket_status", "get_ticket_faults",
    }),
    # 维修员可以查待接单池、本人正在处理的工单和有权查看的故障详情。
    "technician": frozenset({
        "list_pending_tickets", "list_assigned_tickets", "get_ticket_faults",
    }),
}

# 意图名 → 内部操作类型。
# create_ticket / append_fault 是报修类，走"新建/补充"专用节点；
# 其余意图（claim/resolve/accept/reject）直接映射到 TICKET_ACTIONS 的 key。
REPAIR_OPERATIONS = {"create_ticket": "create", "append_fault": "append"}
REPAIR_CHOICES = {"新建": "create", "新建报修": "create", "补充": "append", "补充故障": "append"}

# 操作类型 → 对应的草稿补齐节点。
# 注意：只包含报修类，工单流转类的草稿节点固定是 prepare_ticket_action。
REPAIR_DRAFT_NODES = {"create": "prepare_draft", "append": "prepare_append"}

# 操作类型 → 允许发起该操作的角色。
# 这是整个系统权限判断的单一数据源：
#   - route_turn 里用它判断能否进入写入分支
#   - execute_submit 里用它做最后一道校验
#   - approve_operation 里用它判断能否确认
# 新增操作类型时，只需在 TICKET_ACTIONS 里加一条，这里自动合并。
WRITE_ROLES = {"create": "employee", "append": "employee", **{name: action.role for name, action in TICKET_ACTIONS.items()}}


# MessagesState 管理对话历史，以下字段记录当前报修或工单流转任务。
# 关键设计：draft / submit_data 分离
# - draft：可变的草稿，用户可反复修改设备号、描述、工单号。
# - submit_data：用户点"确认"那一刻冻结的快照，含 request_id 用于幂等。
# 提交节点只读这份数据，保证"用户看到什么就提交什么"。
class ServiceDeskState(MessagesState):
    # 把意图判断、草稿提取、确认后的提交和重试串到同一次报修上。
    trace_id: NotRequired[str]
    # 收集中的操作类型、设备或工单编号、故障描述，以及草稿所处的阶段。
    draft: NotRequired[dict | None]
    # 登录员工名下的设备，用来展示选项并校验用户提供的编号。
    candidate_devices: NotRequired[list[dict[str, str]] | None]
    # 用户确认时保存的提交快照。request_id 用于同一次提交的幂等重试。
    submit_data: NotRequired[dict | None]


# 用 Pydantic 定义模型的结构化输出。
class IntentSchema(BaseModel):
    intent: Literal[
        "create_ticket", "append_fault", "fault_only", "claim_ticket", "resolve_ticket", "accept_ticket",
        "reject_ticket", "other",
    ] = Field(
        description=(
            "用户意图分类。"
            "create_ticket：明确要新建报修单。"
            "append_fault：给已有工单补充故障现象。"
            "fault_only：只描述了故障，没有说明要新建还是补充，例如“显示器屏幕闪烁”。"
            "claim_ticket：明确要接下待接单工单。"
            "resolve_ticket：维修员要提交维修结果并送验收。"
            "accept_ticket：报修人明确验收通过或确认关闭工单。"
            "reject_ticket：报修人明确表示维修未通过并要求退回。"
            "other：查询、闲聊、政策问答，或只说验收但没有通过或退回的决定。"
        )
    )

# 报修类草稿字段提取。新建报修只关心 device_id，补充故障只关心 ticket_id。
class DraftSchema(BaseModel):
    device_id: str | None = Field(None, description="用户明确提供的设备编号")
    ticket_id: str | None = Field(None, description="用户明确提供的工单编号")
    fault_description: str | None = Field(None, description="用户明确描述的故障现象")

# 工单流转草稿字段提取。接单只需 ticket_id，维修还需 resolution，退回还需 reject_reason。
class TicketActionDraftSchema(BaseModel):
    ticket_id: str | None = Field(None, description="用户在本条消息中明确提供的工单编号")
    resolution: str | None = Field(None, description="维修员明确填写的维修结果")
    reject_reason: str | None = Field(None, description="报修人明确填写的退回原因")


def format_policy_answer(payload: dict) -> str | None:
    """将政策原答复与后端返回的条款一起展示。"""
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None

    sources = [
        source for source in payload.get("sources") or []
        if isinstance(source, dict) and all(source.get(key) for key in ("id", "source", "section"))
    ]
    if not sources:
        return answer

    # sources 是送入 RAG 的条款。优先显示答复实际引用的条款，未标注编号时按检索参考展示。
    cited_ids = set(re.findall(r"[\[［](\d+)[\]］]", answer))
    cited = [source for source in sources if str(source["id"]) in cited_ids]
    heading = "政策来源" if cited else "检索参考"
    lines = [
        f"- [{source['id']}] {source['source']}｜{source['section']}"
        for source in cited or sources
    ]
    return "\n".join([answer.rstrip(), "", f"**{heading}**", *lines])


async def build_graph(
    session: ClientSession,
    role: str,
    llm: BaseChatModel,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """为已认证的用户构建查询与报修图。人工确认需要传入 checkpointer。"""
    if role not in ROLE_READ_ONLY_TOOLS:
        raise ValueError("当前账号角色暂未开放服务台对话。")

    # 从 MCP 发现实际注册的工具，并按当前账号的角色筛选。
    tools_response = await session.list_tools()
    available_tools = [
        tool for tool in tools_response.tools if tool.name in ROLE_READ_ONLY_TOOLS[role]
    ]
    allowed_tool_names = {tool.name for tool in available_tools}
    if not allowed_tool_names:
        raise RuntimeError("MCP 服务端未提供当前角色的只读工具。")

    # 把筛选后的 MCP 工具描述和入参 Schema 转成模型可识别的函数定义。
    llm_with_tools = llm.bind_tools([
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in available_tools
    ])

    # 提示词约定越权、缺参数、空结果和接口错误时如何答复。
    system_content = (
        f"你是设备服务台助手，当前登录角色为 {role}。"
        "根据已开放的工具回答查询。用户请求越权时说明权限范围，"
        "缺少必要信息时追问。空列表表示目前没有对应记录，工具出错时说明查询失败。"
        "说明当前账号可用的服务，工单状态以接口返回为准。"
    )
    if "ask_policy" in allowed_tool_names:
        system_content += "涉及公司政策或规则的问题，先调用 ask_policy 获取政策答复和来源。"
    system_message = SystemMessage(content=system_content)

    # 辅助函数：结构化字段提取
    async def extract_fields(schema, prompt: str, trace_id: str, config: RunnableConfig, stage: str):
        """用 with_structured_output 强约束模型输出。

        为什么要 include_raw=True？
        - parsed：给业务层用（提取到的字段）
        - raw：给可观测性用（记录 Token 用量、响应耗时）

        stage 参数用于区分不同提取场景（意图识别/草稿提取等），方便日志检索。
        """
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        with observe_model_call(logger, trace_id=trace_id, stage=stage, thread_id=thread_id) as call:
            output = await llm.with_structured_output(schema, include_raw=True).ainvoke(prompt)
            call.response = output["raw"]
            if output["parsing_error"] is not None:
                raise output["parsing_error"]
            if output["parsed"] is None:
                raise ValueError("模型未返回结构化结果")
            return output["parsed"]

    # 全局路由枢纽
    # 用 Command 直接决定下一步去哪、状态怎么改。
    # Command 比 conditional_edges 更灵活，可以同时更新状态和跳转。
    async def route_turn(
        state: ServiceDeskState, config: RunnableConfig,
    ) -> Command[Literal["agent", "prepare_draft", "prepare_append", "prepare_ticket_action", "approval", "submit", "__end__"]]:
        """五层优先级路由，命中即 Command 跳转：
        1. 提交结果未明（按原标识重试、查询或停止重试）
        2. 草稿等待确认 → 进 approval（触发 interrupt）
        3. 报修方式待选择或草稿收集中 → 保留已收集信息并续接对应节点
        4. 全新意图 → 调 LLM 识别
        5. 权限校验 + 初始化草稿
        """

        text = state["messages"][-1].text.strip()
        draft = state.get("draft") or {}
        operation_type = draft.get("operation_type", "create")

        # 如果当前角色无权操作这个草稿，就把 status 强制置为 None，
        # 跳过所有续接草稿的逻辑，直接走意图识别。
        # 防止越权角色（比如维修员）接到员工的报修草稿，误以为是自己的任务。
        status = draft.get("status") if WRITE_ROLES.get(operation_type) == role else None

        # 报修类回执未明时，重试沿用原 request_id。查询和停止重试都不会发送写请求。
        if operation_type in REPAIR_DRAFT_NODES and status in {"已确认提交", "提交结果待确认"}:
            if text == "重试":
                return Command(goto="submit")
            if text in {"查我的报修", "查询我的报修", "我的报修"}:
                return Command(goto="agent")
            if text == "停止重试":
                return Command(update=action_update(
                    draft, "已停止重试", "已停止重试。原请求可能已写入，请查询「我的报修」核对工单。",
                ), goto=END)
            message = AIMessage(content=(
                "提交结果仍待确认。可回复“重试”用原提交标识核对结果，"
                "也可回复“查我的报修”或“停止重试”。"
            ))
            return Command(update={"messages": [message]}, goto=END)


        # 工单流转类回执未明
        # 工单流转（接单/维修/验收）靠状态条件 UPDATE 保证并发安全，没有幂等键。
        # 重试无意义，只给"核对提示"，引导用户去列表里查实际状态。
        if operation_type in TICKET_ACTIONS and status in {"已确认提交", "结果待核对"} and text == "重试":
            hint = reconciliation_hint(TICKET_ACTIONS[operation_type])
            return Command(update={"messages": [AIMessage(content=hint)]}, goto=END)

        # 草稿等待确认
        # 直接进 approval，触发 interrupt 把草稿给用户看。
        if status == "等待确认":
            return Command(goto="approval")

        # 已收集的故障描述可带到新建或补充草稿。关联的工单号仅在选择补充时使用。
        suggested_description = None
        suggested_ticket = None
        if status == "待选择报修方式":
            if text == "取消":
                return Command(update=action_update(draft, "已取消", "已取消本次报修操作。"), goto=END)
            suggested_description = draft.get("fault_description")
            suggested_ticket = draft.get("ticket_id")
            if text in REPAIR_CHOICES:
                operation_type = REPAIR_CHOICES[text]
                new_draft = {
                    "operation_type": operation_type, "status": "收集中", "fault_description": suggested_description,
                }
                if operation_type == "append" and suggested_ticket:
                    new_draft["ticket_id"] = suggested_ticket
                return Command(update={"draft": new_draft}, goto=REPAIR_DRAFT_NODES[operation_type])

        # 草稿收集中
        # 用户主动取消 → 按操作类型返回对应文案。
        # 否则按 operation_type 分流回对应的补齐节点（多轮补齐不串台）。
        if status == "收集中":
            if text == "取消":
                if operation_type in TICKET_ACTIONS:
                    label = TICKET_ACTIONS[operation_type].label
                else:
                    label = "故障补充" if operation_type == "append" else "报修"
                return Command(update=action_update(draft, "已取消", f"已取消本次{label}。"), goto=END)
            return Command(goto=REPAIR_DRAFT_NODES.get(operation_type, "prepare_ticket_action"))

        # 全新意图识别
        # 没有草稿时，调用结构化模型判断意图。
        trace_id = str(uuid4())
        try:
            action = await extract_fields(
                IntentSchema,
                "判断本条消息是否明确请求新建报修、补充故障、接单、提交维修结果、验收通过或退回。"
                f"只描述故障时返回 fault_only。仅查询列表、状态或规则时返回 other。\n{text}",
                trace_id, config, "intent_routing",
            )
        except Exception:
            logger.exception("服务台意图识别失败")
            return Command(update={
                "trace_id": trace_id,
                "messages": [AIMessage(content="暂时无法识别请求，请稍后再试。")],
            }, goto=END)

        # 模型返回 other → 走只读查询分支
        if action.intent == "other":
            return Command(update={"trace_id": trace_id}, goto="agent")
        if action.intent == "fault_only":
            if role != "employee":
                return Command(update={"trace_id": trace_id}, goto="agent")
            # 最近提交的工单作为一个明确展示的选项。用户选补充后，核验和预览仍会照常执行。
            previous_ticket = suggested_ticket
            if status == "已提交" and operation_type in REPAIR_DRAFT_NODES:
                previous_ticket = draft.get("ticket_id")
            choices = (
                f"你想补充工单 {previous_ticket}，还是新建报修？"
                if previous_ticket else "你想补充已有工单，还是新建报修？"
            )
            return Command(update={
                "trace_id": trace_id,
                "candidate_devices": None,
                "submit_data": None,
                **action_update(
                    {"ticket_id": previous_ticket, "fault_description": text},
                    "待选择报修方式", f"{choices}请回复“补充故障”或“新建报修”。",
                ),
            }, goto=END)

        # 权限校验 + 初始化草稿
        # 把意图名映射到内部 operation_type（create_ticket → create）。
        # 非报修类意图（claim/resolve/accept/reject）本身就是 TICKET_ACTIONS 的 key。
        operation_type = REPAIR_OPERATIONS.get(action.intent, action.intent)

        # 从 WRITE_ROLES 查该操作对应的角色，不匹配就拒绝。
        if WRITE_ROLES[operation_type] != role:
            permitted_role = "维修员" if WRITE_ROLES[operation_type] == "technician" else "报修员工"
            message = AIMessage(content=f"当前账号无权发起该操作，请使用{permitted_role}账号。")
            return Command(update={"trace_id": trace_id, "messages": [message]}, goto=END)

        # 新任务使用新的提交快照。刚向用户询问过报修方式时，仍保留这次收集的故障描述。
        new_draft = {"operation_type": operation_type, "status": "收集中"}
        if operation_type in REPAIR_DRAFT_NODES and suggested_description:
            new_draft["fault_description"] = suggested_description
            if operation_type == "append" and suggested_ticket:
                new_draft["ticket_id"] = suggested_ticket
        return Command(update={
            "trace_id": trace_id,
            "draft": new_draft,
            "candidate_devices": None,
            "submit_data": None,
        }, goto=REPAIR_DRAFT_NODES.get(operation_type, "prepare_ticket_action"))

    # 只读查询分支。
    # 模型根据对话决定直接回答、追问还是调用查询工具。
    async def call_model(state: ServiceDeskState, config: RunnableConfig):
        trace_id = state["trace_id"]
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        with observe_model_call(logger, trace_id=trace_id, stage="desk_decision", thread_id=thread_id) as call:
            call.response = await llm_with_tools.ainvoke([system_message, *state["messages"]])
        return {"messages": [call.response], "trace_id": trace_id}

    # 每个调用都用原 tool_call_id 返回一条 ToolMessage，拒绝或调用失败时也要返回。
    async def execute_tools(state: ServiceDeskState):
        tool_messages = []
        for tool_call in state["messages"][-1].tool_calls:
            name = tool_call["name"]
            call_id = tool_call["id"]
            # 即使模型生成了未绑定的工具名，执行层也会在调用 MCP 前拦截。
            if name not in allowed_tool_names:
                tool_messages.append(ToolMessage(
                    content="权限拒绝：当前角色无权调用此工具。",
                    tool_call_id=call_id,
                    status="error",
                ))
                continue

            try:
                # 政策问答将 trace_id 放进 MCP 元数据，由服务端透传给 RAG 接口。
                # 实现"图→MCP→FastAPI"全链路日志串联。
                kwargs = {"meta": {"trace_id": state["trace_id"]}} if name == "ask_policy" else {}
                result = await session.call_tool(name, arguments=tool_call["args"], **kwargs)
            except Exception:
                logger.exception("服务台工具调用失败 | tool=%s", name)
                tool_messages.append(ToolMessage(
                    content="查询工具调用失败，请稍后再试。",
                    tool_call_id=call_id,
                    status="error",
                ))
                continue

            # 列表工具的业务数据在 result 中，空列表也作为查询结果交给模型。
            structured = result.structured_content
            policy_answer = None
            if result.is_error or structured is None:
                content = "\n".join(part.text for part in result.content if hasattr(part, "text"))
            else:
                payload = structured.get("result", structured)
                content = json.dumps(payload, ensure_ascii=False)
                if name == "ask_policy" and isinstance(payload, dict):
                    policy_answer = format_policy_answer(payload)

            tool_messages.append(ToolMessage(
                content=content,
                tool_call_id=call_id,
                status="error" if result.is_error else "success",
                # 政策展示文本随本次工具消息保存，避免模型汇总时把来源省略。
                artifact=policy_answer,
            ))
        return {"messages": tool_messages}

    # 单独查询政策时展示工具原答复。与其他查询一起执行时，汇总后附上政策原答复和来源。
    async def generate_response(state: ServiceDeskState, config: RunnableConfig):
        tool_messages = []
        for message in reversed(state["messages"]):
            if not isinstance(message, ToolMessage):
                break
            tool_messages.append(message)
        policy_answers = [message.artifact for message in reversed(tool_messages) if message.artifact]
        if policy_answers and len(policy_answers) == len(tool_messages):
            return {"messages": [AIMessage(content="\n\n".join(policy_answers))]}

        # 混合场景，走 LLM
        # 当这一轮工具调用不全是政策问答，LLM 需要：
        # 把多个工具的结果整合成一段连贯的回复
        # 处理工单列表这种结构化数据
        trace_id = state["trace_id"]
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        with observe_model_call(logger, trace_id=trace_id, stage="desk_response", thread_id=thread_id) as call:
            call.response = await llm.ainvoke([system_message, *state["messages"]])
        if policy_answers:
            text = "\n\n".join([call.response.text, "**政策问答原文**", *policy_answers])
            call.response = call.response.model_copy(update={"content": text})
        return {"messages": [call.response]}

    async def check_existing_repair(draft: dict) -> dict | None:
        """查本人该设备的未关闭工单，有冲突或查询错误时返回提示。"""
        try:
            result = await session.call_tool("list_my_tickets", arguments={})
            tickets = tool_payload(result)
            if result.is_error or not isinstance(tickets, list):
                raise ValueError(tool_error_text(result) or "本人工单列表响应无效")
            open_ticket = next((
                ticket for ticket in tickets
                if ticket["device_id"] == draft["device_id"]
                and ticket["status"] in {"pending", "in_progress", "awaiting_acceptance"}
            ), None)
        except Exception:
            logger.exception("建单预览前查询本人工单失败")
            return action_update(draft, "收集中", "暂时无法核验设备是否已有未关闭的工单，请稍后再试。")

        if open_ticket is None:
            return None
        ticket_id = open_ticket["ticket_id"]
        if open_ticket["status"] == "pending":
            return action_update(
                {"ticket_id": ticket_id, "fault_description": draft["fault_description"]},
                "待选择报修方式",
                f"设备已有待接单工单 {ticket_id}。请回复“补充故障”，确认后将这段描述加到该工单。",
            )
        return action_update(
            draft, "提交失败",
            f"设备已有未关闭的工单 {ticket_id}。只有待接单时才能补充故障，请查询「我的报修」。",
        )

    # 报修草稿分支。提取本轮消息里的新信息，和现有草稿合并。
    # 设备编号按本人设备列表校验，缺哪项就追问哪项，两项齐全才进入确认。
    async def prepare_draft(state: ServiceDeskState, config: RunnableConfig):
        """补齐当前草稿，设备编号以本人设备列表为准。"""

        text = state["messages"][-1].text.strip()
        draft = (state.get("draft") or {}).copy()
        candidates = state.get("candidate_devices")

        # 单独回复候选设备编号时可以直接选定设备，并沿用草稿里已收集的故障描述。
        selected_id = next((
            device["device_id"]
            for device in candidates or []
            if device["device_id"].casefold() == text.casefold()
        ), None)

        if selected_id is not None:
            draft["device_id"] = selected_id
        elif text not in REPAIR_CHOICES:
            try:
                # LLM 提取，用结构化模型从文本中抽 device_id / fault_description
                extracted = await extract_fields(
                    DraftSchema,
                    "只提取这条消息明确提供的设备编号与故障现象。缺少的字段返回 null。\n"
                    f"用户消息：{text}",
                    state["trace_id"], config, "draft_extract",
                )
            except Exception:
                logger.exception("报修草稿提取失败")
                return {"messages": [AIMessage(content="暂时无法提取报修信息，请重新描述。")]}

            if extracted.device_id and extracted.device_id.strip():
                draft["device_id"] = extracted.device_id.strip()
            if extracted.fault_description and extracted.fault_description.strip():
                draft["fault_description"] = extracted.fault_description.strip()

        # 首次进入报修时查本人设备。
        # 即使用户一开始就提供了编号，也需要这份列表确认归属。
        if candidates is None:
            try:
                result = await session.call_tool("list_my_devices", arguments={})
                if result.is_error:
                    return {"draft": draft, "messages": [AIMessage(
                        content=tool_error_text(result) or "无法查询本人设备，请稍后再试。",
                    )]}
                candidates = tool_payload(result)
                if not isinstance(candidates, list):
                    raise ValueError("设备列表响应格式错误")
            except Exception:
                logger.exception("报修草稿查询设备失败")
                return {"draft": draft, "messages": [AIMessage(content="无法查询本人设备，请稍后再试。")]}

        # 查询成功且列表为空时结束本次报修。上面的查询失败分支会保留草稿供用户继续。
        # 注意：要先把状态置为"已取消"，否则 route_after_draft 会判断为 END 之外的歧义。
        if not candidates:
            return {
                "candidate_devices": candidates,
                "draft": {**draft, "status": "已取消"},
                "messages": [AIMessage(content="您名下没有可供报修的设备。")],
            }

        # 设备校验，设备号必须在本人设备列表里（用 casefold 忽略大小写）。
        valid_ids = {device["device_id"].casefold(): device["device_id"] for device in candidates}
        requested_id = draft.get("device_id") or ""
        draft["device_id"] = valid_ids.get(requested_id.casefold())

        if not draft["device_id"]:
            # 设备号不合法或没给 → 展示可选项（附带"不在列表中"的原因）
            options = "\n".join(f"- {device['device_name']}：{device['device_id']}" for device in candidates)
            reason = f"设备 {requested_id} 不在本人设备列表中。\n" if requested_id else ""
            message = f"{reason}请选择需要报修的设备编号：\n{options}"
        elif not draft.get("fault_description"):
            # 设备有了，描述缺 → 追问
            message = f"已选定设备 {draft['device_id']}。请补充故障描述。"
        elif len(draft["fault_description"]) > MAX_FAULT_DESCRIPTION_LENGTH:
            # 描述超长 → 清空让用户重填
            draft["fault_description"] = None
            message = f"故障描述最多 {MAX_FAULT_DESCRIPTION_LENGTH} 字符，请重新描述。"
        else:
            # 预览前查本人未关闭工单。即使模型误选了新建，也先让用户决定是否转到原单补充。
            conflict = await check_existing_repair(draft)
            if conflict:
                return {"candidate_devices": candidates, **conflict}

            # 通过预览也可能遇到并发建单，FastAPI 写入时仍由数据库唯一索引拦截重复提交。
            draft["status"] = "等待确认"
            return {"candidate_devices": candidates, "draft": draft}

        return {"candidate_devices": candidates, "draft": draft, "messages": [AIMessage(content=message)]}

    # 补充故障沿用多轮草稿。缺工单号或故障描述时先追问，收齐后核验工单。
    async def prepare_append(state: ServiceDeskState, config: RunnableConfig):
        """补齐 append 草稿。缺工单号或描述时追问；收齐后核验工单状态。"""

        text = state["messages"][-1].text.strip()
        draft = state["draft"].copy()

        # 用结构化模型提取本轮的工单号和故障描述。用户只选了操作类型时，沿用草稿中已收集的字段。
        if text not in REPAIR_CHOICES:
            try:
                extracted = await extract_fields(
                    DraftSchema,
                    "从这条用户消息提取明确提供的工单编号和新增故障描述，缺少的字段返回 null。"
                    "如果用户只回复工单编号，保留故障描述为空。\n"
                    f"用户消息：{text}",
                    state["trace_id"], config, "append_draft_extract",
                )
            except Exception:
                logger.exception("补充故障草稿提取失败")
                return {"messages": [AIMessage(content="暂时无法提取补充信息，请重新描述。")]}

            # 只合并本轮提供的字段。用户下一轮只回复工单号时，保留之前收集的故障描述。
            for field in ("ticket_id", "fault_description"):
                value = (getattr(extracted, field) or "").strip()
                if value:
                    draft[field] = value

        ticket_id = draft.get("ticket_id") or ""
        description = draft.get("fault_description") or ""

        # 校验顺序：先长度，后完整性
        # 输入超长时只清除无效字段，让用户在同一个草稿里更正。
        if len(ticket_id) > MAX_TICKET_ID_LENGTH:
            draft["ticket_id"] = None
            message = f"工单编号最多 {MAX_TICKET_ID_LENGTH} 字符，请重新输入。"
        elif len(description) > MAX_FAULT_DESCRIPTION_LENGTH:
            draft["fault_description"] = None
            message = f"故障描述最多 {MAX_FAULT_DESCRIPTION_LENGTH} 字符，请重新描述。"
        elif not ticket_id:
            message = "请提供要补充故障的工单编号。"
        elif not description:
            message = "请描述要补充的故障现象。"
        else:
            # 核验，信息齐全后调 MCP 的 get_ticket_status 确认：
            # 1. 工单号匹配（防后端返回错单）
            # 2. 状态为 pending（其它状态给出针对性提示）
            # 注意：这是"预览前"的核验。确认后 FastAPI 提交时还会再校验一次，
            # 处理"预览后、确认前工单被接走"的竞态。
            return await verify_append_draft(
                draft, config, session=session, logger=logger, trace_id=state["trace_id"],
            )

        return {"draft": draft, "messages": [AIMessage(content=message)]}

    # 模型只从本轮消息提取明确提供的编号、维修结果或退回原因。
    # 可操作工单由后端列表确定，单独回复已展示的候选编号可以直接选中。
    async def prepare_ticket_action(state: ServiceDeskState, config: RunnableConfig):
        """补齐工单流转草稿（接单/维修/验收/退回）。

        关键设计：
        - 可操作工单列表由后端确定（存进 candidate_ticket_ids），用户回复编号直接选中，跳过 LLM
        - 操作所需的额外字段（resolution / reject_reason）由 TICKET_ACTIONS[x].detail 动态决定
        - 最终走 preview_ticket_action 委托
        """

        text = state["messages"][-1].text.strip()
        draft = state["draft"].copy()
        action = TICKET_ACTIONS[draft["operation_type"]]

        if text in draft.get("candidate_ticket_ids", []):
            draft["ticket_id"] = text
        else:
            try:
                # LLM 提取，只抽本条消息明确提供的字段
                extracted = await extract_fields(
                    TicketActionDraftSchema,
                    f"当前操作是{action.label}。只提取本条用户消息明确提供的工单编号或填写内容。"
                    f"用户未提供的字段返回 null。单独提供工单编号时仅填写 ticket_id。\n用户消息：{text}",
                    state["trace_id"], config, "ticket_action_extract",
                )
            except Exception:
                logger.exception("工单流转草稿提取失败")
                return {"messages": [AIMessage(content="暂时无法提取工单操作信息，请重新描述。")]}

            ticket_id = (extracted.ticket_id or "").strip()

            # 二次校验，ticket_id 必须真的在文本里出现过，防止模型幻觉。
            if ticket_id and ticket_id in text:
                draft["ticket_id"] = ticket_id

            # 动态字段，不同操作需要的额外字段不同：
            # - claim_ticket：action.detail 为 None，不需要额外字段
            # - resolve_ticket：detail = ("resolution", ...)，需要维修结果
            # - reject_ticket：detail = ("reject_reason", ...)，需要退回原因
            if action.detail:
                field, _, _ = action.detail
                detail = (getattr(extracted, field) or "").strip()
                if detail:
                    draft[field] = detail

        return await preview_ticket_action(session, draft)

    # 共用确认节点
    async def approve_operation(state: ServiceDeskState):
        """所有操作共用的确认节点。

        按 operation_type 分派确认逻辑：
        - 报修类（create/append）：走 human_approval，经典"确认/取消"两选一
        - 工单流转类（claim/resolve/accept/reject）：走 approve_ticket_action，
          生成对应的 submit_data 快照
        """

        draft = state.get("draft") or {}
        operation_type = draft.get("operation_type", "create")

        # 这里再校验一次角色和状态。
        # 虽然 route_turn 已经拦过一次，但 approval 节点是另一条路径，
        # 万一未来新增了直连 approval 的路径，这里能兜底。
        if WRITE_ROLES.get(operation_type) != role or draft.get("status") != "等待确认":
            return action_update(draft, "操作失败", "当前会话没有可确认的工单操作。")

        if operation_type in TICKET_ACTIONS:
            return approve_ticket_action(draft)
        update = await human_approval(state)
        revised = update.get("draft") or {}
        if (
            operation_type == "create"
            and revised.get("status") == "等待确认"
            and revised["device_id"] != draft["device_id"]
        ):
            # 换设备也要重新查未关闭的工单，再决定是否展示新的建单草稿。
            conflict = await check_existing_repair(revised)
            if conflict:
                return conflict
        return update

    # 共用提交节点
    # 注意：纯程序调用，不经过 LLM
    # 写操作的参数必须精确一致。
    async def execute_submit(state: ServiceDeskState, config: RunnableConfig):
        """所有操作共用的提交节点。

        按 operation_type 分派提交逻辑：
        - 报修类：走 submit_repair，按 create/append 调不同 MCP 工具，有幂等 request_id
        - 工单流转类：走 submit_ticket_action，调对应的 MCP 工具，靠状态条件 UPDATE 保证并发安全
        """

        draft = state.get("draft") or {}
        operation_type = draft.get("operation_type", "create")

        # 最后一次角色校验。
        if WRITE_ROLES.get(operation_type) != role:
            return action_update(draft, "操作失败", "当前角色无权执行此工单操作。")

        if operation_type in TICKET_ACTIONS:
            return await submit_ticket_action(
                session, draft, state.get("submit_data") or {}, config, trace_id=state["trace_id"],
            )
        update = await submit_repair(state, config, session=session, logger=logger)
        if (update.get("draft") or {}).get("status") == "提交结果待确认":
            update["messages"][-1].content += "\n也可回复“查我的报修”或“停止重试”。"
        return update

    # 路由函数
    def route_after_model(state: ServiceDeskState):
        """模型有 tool_calls 走 tools；否则直接结束本轮。"""
        message = state["messages"][-1]
        return "tools" if isinstance(message, AIMessage) and message.tool_calls else END

    def route_after_draft(state: ServiceDeskState):
        """草稿齐了（status=等待确认）就去 approval，否则结束（等用户下轮输入）。"""
        return "approval" if (state.get("draft") or {}).get("status") == "等待确认" else END

    def route_after_approval(state: ServiceDeskState):
        """确认后三态路由：
        - "已确认提交" → 去提交
        - "等待确认"（用户输入了无效指令，approve_operation 没改状态）→ 回 approval 重新 interrupt
        - 其它（已取消等）→ 结束
        """
        status = (state.get("draft") or {}).get("status")
        if status == "已确认提交":
            return "submit"
        if status == "等待确认":
            return "approval"
        return END

    # 组装主图。查询、报修和工单流转共用入口，所有业务写入先经过确认。
    workflow = StateGraph(ServiceDeskState)
    workflow.add_node("route_turn", route_turn)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", execute_tools)
    workflow.add_node("respond", generate_response)
    workflow.add_node("prepare_draft", prepare_draft)
    workflow.add_node("prepare_append", prepare_append)
    workflow.add_node("prepare_ticket_action", prepare_ticket_action)
    workflow.add_node("approval", approve_operation)
    workflow.add_node("submit", execute_submit)

    workflow.add_edge(START, "route_turn")

    # 查询路径在生成答复后结束。模型直接回答时可跳过工具和汇总节点。
    # 只读分支：agent 决定要不要调工具
    workflow.add_conditional_edges("agent", route_after_model, {"tools": "tools", END: END})
    workflow.add_edge("tools", "respond")
    workflow.add_edge("respond", END)

    # 草稿缺信息时结束本轮并等待输入。确认通过后提交，修改或无效指令会再次进入确认。
    # 三条草稿补齐路径，都共用 approval → submit
    workflow.add_conditional_edges("prepare_draft", route_after_draft, {"approval": "approval", END: END})
    workflow.add_conditional_edges("prepare_append", route_after_draft, {"approval": "approval", END: END})
    workflow.add_conditional_edges("prepare_ticket_action", route_after_draft, {"approval": "approval", END: END})

    # 确认 → 提交 / 再次确认 / 结束
    # 注意：这里用列表形式（而不是字典），因为 route_after_approval 返回的字符串本身就是节点名。
    workflow.add_conditional_edges("approval", route_after_approval, ["submit", "approval", END])
    workflow.add_edge("submit", END)

    return workflow.compile(checkpointer=checkpointer)


async def run_agent_cli():
    api_session = await open_api_session()
    if api_session is None:
        return
    if api_session.role not in ROLE_READ_ONLY_TOOLS:
        print("当前账号角色暂未开放服务台对话。")
        return

    print(f"\n 登录成功 | 员工编号: {api_session.user_id} | 角色: {api_session.role}")
    server_params = mcp_server_params(api_session.api_base_url, api_session.token)
    async with stdio_client(server_params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        app = await build_graph(session, api_session.role, get_llm(), checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": f"session_{api_session.user_id}"}}
        # 普通输入作为新消息，有待确认草稿时用同一个线程恢复中断。
        pending_draft = None
        while True:
            if pending_draft is None:
                prompt = "\n 用户（回车退出）: "
            elif pending_draft.get("operation_type") in TICKET_ACTIONS:
                print(f"\n {ticket_action_preview(pending_draft)}")
                prompt = " 请回复确认或取消（回车退出）: "
            elif pending_draft.get("operation_type") == "append":
                print(f"\n 补充故障草稿｜工单 {pending_draft['ticket_id']}｜故障 {pending_draft['fault_description']}")
                prompt = " 请回复确认或取消（回车退出）: "
            else:
                print(f"\n 报修草稿｜设备 {pending_draft['device_id']}｜故障 {pending_draft['fault_description']}")
                prompt = " 请回复确认、取消或换成设备编号（回车退出）: "

            try:
                text = (await asyncio.to_thread(input, prompt)).strip()
            except EOFError:
                return
            if not text:
                return

            turn = {"messages": [HumanMessage(content=text)]} if pending_draft is None else Command(resume=text)
            pending_draft = None
            # 读完本轮事件流后再接收下一条输入。上方用线程读取终端，避免阻塞 MCP 的异步通信。
            async for event in app.astream(turn, config=config):
                if "__interrupt__" in event:
                    pending_draft = event["__interrupt__"][0].value
                    continue
                for update in event.values():
                    for message in (update or {}).get("messages", []):
                        if isinstance(message, AIMessage) and not message.tool_calls and message.content:
                            print(f" 助手: {message.content}")


if __name__ == "__main__":
    try:
        asyncio.run(run_agent_cli())
    except KeyboardInterrupt:
        pass
