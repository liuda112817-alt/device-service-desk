"""报修图共用的工单核验、人工确认和提交逻辑。

这个模块是"新建报修"和"补充故障"两条路径的公共组件：
1. verify_append_draft：补充故障前，先查一次工单状态（预览前检查）
2. human_approval：等待用户确认，把可编辑的草稿冻结成提交快照
3. submit_repair：真正执行写操作（调用 MCP 工具）

核心设计:
- 草稿（draft）是用户可变的，确认后的快照（submit_data）是冻结的。
- 提交节点只读快照，保证"用户看到什么就提交什么"。
- 回执丢失时，保留原 request_id 让用户重试，依靠后端幂等保证不重复建单。
"""

import logging
import re
import time
import uuid

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from mcp import ClientSession

# 与数据库 CHECK 约束保持一致的长度限制
MAX_TICKET_ID_LENGTH = 50
MAX_FAULT_DESCRIPTION_LENGTH = 500

# 新建用设备编号定位目标，补充故障用已有工单编号定位。
SUBMISSION_TOOLS = {
    "create": ("create_repair_ticket", "device_id"),
    "append": ("append_repair_fault", "ticket_id"),
}

# MCP 返回结果处理工具
def tool_payload(result):
    structured = getattr(result, "structured_content", getattr(result, "structuredContent", None)) or {}
    return structured.get("result", structured)


def tool_error_text(result):
    return "\n".join(part.text for part in result.content if hasattr(part, "text"))

# 补充故障前的核验（预览前检查）
async def verify_append_draft(
    draft: dict, config: RunnableConfig, *, session: ClientSession, logger: logging.Logger, trace_id: str,
):
    """补充故障前核验本人待接单工单，核验通过后才展示确认草稿。

    为什么要在提交前先查一次？
    - 用户看到"即将提交"的确认框时，如果工单已经被关闭/被接走，
      提交必然失败，体验很差。
    - 提前查一次，能给出针对性提示，避免用户白等。

    注意：这是"乐观"核验。真正提交时（submit_repair 里调 MCP），
    FastAPI 会再校验一次状态，处理"预览后、确认前"这段时间的竞态。
    """

    draft = draft.copy()
    ticket_id = draft["ticket_id"].strip()
    description = draft["fault_description"].strip()

    # 长度校验，与数据库 CHECK 约束保持一致
    if (
        not 1 <= len(ticket_id) <= MAX_TICKET_ID_LENGTH
        or not 1 <= len(description) <= MAX_FAULT_DESCRIPTION_LENGTH
    ):
        draft["status"] = "提交失败"
        return {"draft": draft, "messages": [AIMessage(
            content=(
                f"请输入有效工单编号（最多 {MAX_TICKET_ID_LENGTH} 字符）"
                f"和故障描述（最多 {MAX_FAULT_DESCRIPTION_LENGTH} 字符）。"
            ),
        )]}

    thread_id = config.get("configurable", {}).get("thread_id", "unknown")
    started = time.perf_counter()
    verify_status = "exception" # 默认视为异常，成功路径会覆盖它

    try:
        # 查询接口用当前会话校验报修人。拿到回执后还要核对工单号和状态。
        result = await session.call_tool("get_ticket_status", arguments={"ticket_id": ticket_id})

        if result.is_error:
            # 查询本身失败（比如工单不存在、越权、网络错误）
            message = tool_error_text(result) or "无法查询该工单。"
            verify_status = "error"
        else:
            ticket = tool_payload(result)

            # 防错单，后端返回的 ticket_id 必须和用户输入的匹配
            if not isinstance(ticket, dict) or ticket.get("ticket_id") != ticket_id:
                message = "无法核验指定的工单。"
                verify_status = "invalid"
            elif ticket.get("status") == "pending":
                # 核验通过，只有待接单（pending）才允许补充故障。
                # 用户确认后，写接口会在事务里重新检查状态。
                # 状态改为"等待确认"，交给 human_approval 触发 interrupt。
                draft.update(ticket_id=ticket_id, fault_description=description, status="等待确认")
                verify_status = "pending"
                return {"draft": draft}
            elif ticket.get("status") == "closed":
                # 已关闭：给出具体原因
                message = "工单已关闭，不能继续补充故障。"
                verify_status = "closed"
            else:
                # in_progress / awaiting_acceptance 等其它状态
                message = "只有待接单的工单可以补充故障。"
                verify_status = "invalid_status"
    except Exception:
        logger.exception("补充故障预览时查询工单失败 | ticket_id=%s", ticket_id)
        message = "查询工单失败，请稍后重试。"
    finally:
        logger.info(
            "query_execute | trace_id=%s | thread_id=%s | ticket_id=%s | result=%s | duration_ms=%.2f",
            trace_id, thread_id, ticket_id, verify_status, (time.perf_counter() - started) * 1000,
        )

    # 核验未通过：把状态标为"提交失败"，保留草稿让用户修正后重试
    draft["status"] = "提交失败"
    return {"draft": draft, "messages": [AIMessage(content=message)]}

# 人工确认（两条路径共用）
async def human_approval(state):
    """等待用户确认，将可编辑的草稿保存为提交快照。

    核心工作：
    1. interrupt(draft) —— 图在这里暂停，把草稿推给客户端
    2. 用户回复后（Command(resume=...)），根据决策修改草稿
    3. 确认时把「当前草稿」冻结成 submit_data，生成 request_id（用于幂等）
    4. 后续 submit_repair 只读 submit_data，保证提交的参数就是用户看到的内容
    """

    draft = state.get("draft")
    if not draft or draft.get("status") != "等待确认":
        return {}

    # interrupt 把可编辑的草稿交给调用端。
    # 用 Command(resume=...) 恢复后，这里收到用户指令（"确认"/"取消"/"换成 XXX"）。
    decision = interrupt(draft)
    user_decision = decision.strip() if isinstance(decision, str) else ""

    new_draft = draft.copy()
    new_submit_data = state.get("submit_data")
    operation_type = draft.get("operation_type", "create")
    _, target_field = SUBMISSION_TOOLS[operation_type] # 目标字段：create→device_id，append→ticket_id

    if user_decision == "确认":
        new_draft["status"] = "已确认提交"

        # 幂等核心，判断是否需要生成新的 request_id：
        # - 如果是首次确认（无历史 request_id）→ 生成新的
        # - 如果操作类型、目标、描述三者任一发生变化 → 生成新的
        # - 否则（同一次提交的重试）→ 沿用原 request_id，让后端幂等去重
        if (
            not (new_submit_data or {}).get("request_id")
            or new_submit_data.get("operation_type", "create") != operation_type
            or new_submit_data.get(target_field) != draft[target_field]
            or new_submit_data.get("fault_description") != draft["fault_description"]
        ):
            new_submit_data = {
                "operation_type": operation_type,
                target_field: draft[target_field],
                "fault_description": draft["fault_description"],
                "request_id": str(uuid.uuid4()),
            }

        msg_content = " 草稿已确认，正在补充故障。" if operation_type == "append" else " 草稿已确认，正在为您提交工单..."

    elif user_decision == "取消":
        # 用户主动取消：状态直接置为已取消，后续路由会识别为终态
        new_draft["status"] = "已取消"
        msg_content = " 已取消本次故障补充。" if operation_type == "append" else " 已取消本次报修。"

    elif operation_type == "append":
        # 补充故障固定关联一张工单，确认阶段只接收"确认"或"取消"。
        # 这里给用户一个明确的提示，避免他输入无效指令。
        msg_content = " 请回复“确认”或“取消”。"

    else:
        # 新建报修可以从本人设备列表换一台。更新后的草稿需要再次确认。
        # 注意：正则只匹配 "换成 XXX"，避免误识别用户的闲聊。
        match = re.fullmatch(r"换成\s*(\S+)", user_decision)
        if match:
            requested_device = match.group(1)
            candidates = state.get("candidate_devices") or []
            # 用 casefold 忽略大小写，构建"小写 ID → 原始 ID"的映射
            valid_ids = {device["device_id"].casefold(): device["device_id"] for device in candidates}
            new_device_id = valid_ids.get(requested_device.casefold())

            if new_device_id:
                # 设备存在：更新草稿，状态保持"等待确认"，
                # 路由会把图送回 approval 节点，再次 interrupt 让用户确认。
                new_draft["device_id"] = new_device_id
                new_draft["status"] = "等待确认"
                msg_content = f" 已更换为设备 {new_device_id}，请确认更新后的报修草稿。"
            else:
                # 设备不存在：给出提示，但状态保持"等待确认"，用户可继续修正
                msg_content = f" 设备 {requested_device} 不在候选列表中，请重新输入正确的设备编号。"
        else:
            # 完全不认识的指令：提示用户正确的输入格式
            msg_content = " 无法识别您的修改指令，请回复“确认”、“取消”或“换成 DEV-XXX”。"

    return {"draft": new_draft, "submit_data": new_submit_data, "messages": [AIMessage(content=msg_content)]}

# 提交（两条路径共用）
async def submit_repair(state, config: RunnableConfig, *, session: ClientSession, logger: logging.Logger):
    """提交已确认的快照，结果未知时保留原提交标识。

    核心流程：
    1. 校验草稿状态和快照的一致性（防止快照被篡改）
    2. 提前把状态设为"提交结果待确认"
    3. 调用 MCP 工具执行写操作
    4. 根据回执更新最终状态
    5. 回执丢失时保留快照，让用户用同一个 request_id 重试（依赖后端幂等）
    """

    data = state.get("submit_data") or {}
    draft = (state.get("draft") or {}).copy()
    operation_type = draft.get("operation_type", "create")
    tool_name, target_field = SUBMISSION_TOOLS[operation_type]

    # 严格校验，提交前再核对一遍：
    # - 草稿状态必须是"已确认提交"或"提交结果待确认"（重试场景）
    # - 快照和草稿的 operation_type、目标字段、描述必须完全一致
    # 任何一项不一致 → 拒绝提交，防止"用户看到的"和"实际提交的"不符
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

    # 请求参数直接取自提交快照，模型不参与写入，也不参与生成重试参数。
    arguments = {
        target_field: data[target_field],
        "fault_description": data["fault_description"],
        "request_id": request_id,
    }
    # 收到明确回执前，提交结果视为未知。回执丢失时用原 request_id 核对结果。
    draft["status"] = "提交结果待确认"

    start_time = time.perf_counter()
    try:
        result = await session.call_tool(tool_name, arguments=arguments)

        is_error = getattr(result, "is_error", getattr(result, "isError", False))

        if is_error:
            err_text = tool_error_text(result) or "工单服务拒绝了本次提交。"
            draft["status"] = "提交失败"
            return {"draft": draft, "messages": [AIMessage(content=f" 提交失败：{err_text}")]}

        # 回执字段齐全才更新为已提交。建单显示工单编号和状态，补充故障显示故障编号。
        receipt = tool_payload(result)
        message = "未收到完整的工单回执。"

        if isinstance(receipt, dict):
            ticket_id = receipt.get("ticket_id")

            if operation_type == "append":
                # 补充故障：需要 ticket_id、fault_id、added 三个字段都齐全
                fault_id = receipt.get("fault_id")
                added = receipt.get("added")
                if ticket_id == data["ticket_id"] and fault_id and isinstance(added, bool):
                    draft.update(status="已提交", fault_id=fault_id, added=added)
                    outcome = "补充故障成功" if added else "该故障已记录"
                    return {"draft": draft, "messages": [AIMessage(content=(
                        f" {outcome}。\n工单编号：{ticket_id}\n故障编号：{fault_id}"
                    ))]}
            elif ticket_id and receipt.get("status"):
                # 新建报修：需要 ticket_id 和 status 字段
                draft.update(status="已提交", ticket_id=ticket_id)
                return {"draft": draft, "messages": [AIMessage(content=(
                    f" 报修工单提交成功！\n工单编号：{ticket_id}\n当前状态：{receipt['status']}"
                ))]}

            # 回执里可能有 detail 字段，说明后端返回了部分数据但字段不齐
            message = receipt.get("detail") or message
    except Exception:
        logger.exception("未取得工单提交结果")
        message = "未收到工单回执。"
    finally:
        logger.info(
            "submit_execute | trace_id=%s | thread_id=%s | request_id=%s | operation_type=%s | status=%s | duration_ms=%.2f",
            trace_id, thread_id, request_id, operation_type, draft["status"], (time.perf_counter() - start_time) * 1000,
        )

    return {"draft": draft, "messages": [AIMessage(content=(
        f" 提交结果待确认：{message}\n请回复“重试”，用原提交标识核对结果。"
    ))]}
