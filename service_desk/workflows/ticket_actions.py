"""接单、维修结果和验收共享的草稿核验与提交逻辑。

这个模块是工单流转（接单/维修/验收/退回）的公共组件，与 repair_submission.py 的报修类逻辑并列。

核心设计：
1. 用 TicketAction 数据类 + TICKET_ACTIONS 注册表，把"角色、列表工具、源/目标状态、额外字段"全部数据化，
   新增一种操作只需加一条注册项，不需要改任何流程代码。
2. 预览前先查列表核验工单是否存在、状态是否可操作，避免用户看到"注定失败"的确认框。
3. 确认快照只包含接口需要的字段（ticket_id + 可选 detail），避免把展示用的字段一起提交。
4. 提交后的回执不明确时，不猜测结果，而是引导用户查状态（工单流转没有幂等键，重试无意义）。
"""

import logging
import time
from dataclasses import dataclass

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from mcp import ClientSession

from service_desk.workflows.repair_submission import MAX_TICKET_ID_LENGTH, tool_error_text, tool_payload

logger = logging.getLogger(__name__)

# 工单流转操作的元数据
@dataclass(frozen=True)
class TicketAction:
    """工单流转操作的元数据。

    frozen=True 的作用：注册表不可变，防止运行期被意外篡改。
    所有 TICKET_ACTIONS 都是模块级常量，天然线程安全。

    字段说明：
    - label:          中文标签，用于向用户展示（"接单"/"提交维修结果"等）
    - role:           允许发起此操作的角色（employee / technician）
    - list_tool:      预览时用来拉取候选工单的 MCP 只读工具
    - source_status:  可操作的工单状态（预览时用它过滤候选）
    - result_status:  操作成功后工单的新状态（用于校验回执）
    - detail:         额外字段三元组 (字段名, 中文标签, 长度上限)
                      接单/验收通过不需要额外字段，维修/退回需要
    """
    label: str
    role: str
    list_tool: str
    source_status: str
    result_status: str
    detail: tuple[str, str, int] | None = None

# 工单流转操作的注册表
# 这是整个流转系统的单一数据源：
# - 主图里用 TICKET_ACTIONS[operation_type].role 做权限校验
# - preview_ticket_action 用它决定查哪个列表、过滤什么状态
# - approve_ticket_action 用它生成 submit_data
# - submit_ticket_action 用它确定 MCP 工具名和回执校验规则
# 新增一种流转操作（比如"取消工单"）时，只需在这里加一行，主图自动支持。
# 候选来自当前登录人的 MCP 会话。角色决定可发起的动作，列表决定可选择的工单。
TICKET_ACTIONS = {
    # 维修员接单：pending → in_progress，不需要额外字段
    "claim_ticket": TicketAction(
        "接单", "technician", "list_pending_tickets", "pending", "in_progress"
    ),
    # 维修员提交维修结果：in_progress → awaiting_acceptance，需要填写维修结果
    "resolve_ticket": TicketAction(
        "提交维修结果", "technician", "list_assigned_tickets", "in_progress", "awaiting_acceptance",
        ("resolution", "维修结果", 1000),
    ),
    # 员工验收通过：awaiting_acceptance → closed，不需要额外字段
    "accept_ticket": TicketAction(
        "验收通过", "employee", "list_my_tickets", "awaiting_acceptance", "closed"
    ),
    # 员工验收退回：awaiting_acceptance → in_progress，需要填写退回原因
    "reject_ticket": TicketAction(
        "验收退回", "employee", "list_my_tickets", "awaiting_acceptance", "in_progress",
        ("reject_reason", "退回原因", 500),
    ),
}
# 状态的中文标签映射。给用户展示时用中文，避免暴露内部状态码
STATUS_LABELS = {
    "pending": "待接单",
    "in_progress": "处理中",
    "awaiting_acceptance": "待验收",
    "closed": "已关闭",
}

# 通用辅助函数
def action_update(draft: dict, status: str, message: str) -> dict:
    """构造节点返回值：更新草稿状态 + 输出一条 AIMessage。

    用 {**draft, "status": status} 保留草稿的其它字段（ticket_id、detail 等），
    只覆盖状态字段。这样下次续接草稿时不会丢失信息。
    """
    return {"draft": {**draft, "status": status}, "messages": [AIMessage(content=message)]}


def reconciliation_hint(action: TicketAction) -> str:
    """回执不明时，按角色和操作类型给出不同的"去哪个列表核对"的提示。

    为什么要区分角色？
    - 员工验收/退回：去"我的报修"查工单状态
    - 维修员接单：去"我的待处理工单"查是否接到了
    - 维修员提交维修结果：去"我的待处理"查，或找报修人确认是否进待验收
    """
    if action.role == "employee":
        return "请通过「我的报修」核对工单状态。"
    if action.source_status == "pending":
        return "请通过「我的待处理工单」核对是否已接到这张工单。"
    return "请查询「我的待处理工单」，或请报修人核对是否已进入待验收。"

# 预览：补齐草稿 + 核验工单
async def preview_ticket_action(session: ClientSession, draft: dict) -> dict:
    """用实际工单列表核验目标，并在缺少编号或说明时继续收集。

    流程：
    1. 检查 ticket_id 长度
    2. 查列表工具（list_pending_tickets / list_assigned_tickets / list_my_tickets）
    3. 过滤出状态为 source_status 的候选
    4. 用户没给编号 → 展示候选列表
    5. 用户给了不在候选里的编号 → 提示重选
    6. 需要额外字段（resolution / reject_reason）→ 检查长度和非空
    7. 全部齐了 → 把工单摘要存入 draft["ticket"]，状态设为"等待确认"
    """
    draft = draft.copy()
    action = TICKET_ACTIONS[draft["operation_type"]]
    ticket_id = draft.get("ticket_id") or ""

    # 长度校验，超出数据库约束直接拒绝
    if len(ticket_id) > MAX_TICKET_ID_LENGTH:
        draft["ticket_id"] = None
        return action_update(draft, "收集中", f"工单编号最多 {MAX_TICKET_ID_LENGTH} 字符，请重新输入。")

    # 查列表，调用对应的只读工具，拿到可操作工单列表。
    # 列表工具在 ROLE_READ_ONLY_TOOLS 里，按角色做了隔离。
    try:
        response = await session.call_tool(action.list_tool, arguments={})
        if response.is_error:
            return action_update(
                draft, "收集中", tool_error_text(response) or "暂时无法查询工单，请稍后再试。",
            )
        tickets = tool_payload(response)
        if not isinstance(tickets, list):
            raise ValueError("工单列表返回格式错误")
    except Exception:
        logger.exception("查询工单候选失败 | tool=%s", action.list_tool)
        return action_update(draft, "收集中", "暂时无法查询工单，请稍后再试。")

    # 过滤候选，只保留当前账号可操作且状态匹配的工单。
    # 注意：这里只是"预览"，真正提交时 PostgreSQL 的 UPDATE 会再校验一次
    # （状态条件更新，比如 WHERE status = 'pending'），所以即使预览后状态变了，
    # 提交也不会产生错误结果，只会给用户"结果待核对"的提示。
    candidates = {
        row["ticket_id"]: row for row in tickets
        if isinstance(row, dict) and row.get("ticket_id") and row.get("status") == action.source_status
    }

    if not candidates:
        return action_update(draft, "操作失败", f"目前没有可以{action.label}的工单。")

    # 用户给的编号不在候选中，展示候选列表让用户重选
    if ticket_id not in candidates:
        draft["ticket_id"] = None
        draft["candidate_ticket_ids"] = list(candidates) # 缓存候选，供快速通道匹配
        options = "\n".join(
            f"- {row['ticket_id']}｜设备 {row.get('device_id', '—')}｜{row.get('fault_description', '')}"
            for row in candidates.values()
        )
        prefix = f"工单 {ticket_id} 不在可操作列表中。\n" if ticket_id else ""
        return action_update(draft, "收集中", f"{prefix}请选择工单编号：\n{options}")

    # 需要额外字段时校验
    # - claim_ticket / accept_ticket：action.detail 为 None，跳过
    # - resolve_ticket：需要 resolution
    # - reject_ticket：需要 reject_reason
    if action.detail:
        field, label, limit = action.detail
        value = (draft.get(field) or "").strip()
        if len(value) > limit:
            draft[field] = None
            return action_update(draft, "收集中", f"{label}最多 {limit} 字符，请重新输入。")
        if not value:
            # 编号有了但缺说明：追问
            return action_update(draft, "收集中", f"已选定工单 {ticket_id}，请填写{label}。")
        draft[field] = value

    # 信息齐全，把工单摘要存进 draft["ticket"]，供 ticket_action_preview 展示。
    # 只保留展示用的关键字段，避免把整个工单对象塞进草稿。
    ticket = candidates[ticket_id]
    draft.pop("candidate_ticket_ids", None) # 清掉快速通道缓存，保持草稿干净
    draft["ticket"] = {
        key: ticket[key] for key in ("device_id", "fault_description", "resolution", "reject_reason") if ticket.get(key)
    }
    draft["status"] = "等待确认"
    return {"draft": draft}

# CLI 展示：格式化草稿
def ticket_action_preview(draft: dict) -> str:
    """按操作类型格式化草稿，供 CLI 展示给用户。

    不同操作展示不同字段：
    - 所有操作都展示：操作名称、工单号、当前状态
    - 有设备号：展示设备
    - 有故障描述：展示故障
    - 有维修结果：展示（供验收时查看）
    - 上次退回的工单（source_status=in_progress）：展示退回原因，提醒维修员为什么被退回
    - 需要额外字段：展示用户填写的值（resolution / reject_reason）
    """
    action = TICKET_ACTIONS[draft["operation_type"]]
    ticket = draft.get("ticket") or {}

    # 第一行：操作名 + 工单号 + 当前状态
    lines = [f"{action.label}草稿｜工单 {draft['ticket_id']}｜状态 {STATUS_LABELS[action.source_status]}"]

    if ticket.get("device_id"):
        lines.append(f"设备：{ticket['device_id']}")
    if ticket.get("fault_description"):
        lines.append(f"故障：{ticket['fault_description']}")
    if ticket.get("resolution"):
        lines.append(f"待验收的维修结果：{ticket['resolution']}")
    # 返工单：维修员需要看到上次为什么被退回
    if action.source_status == "in_progress" and ticket.get("reject_reason"):
        lines.append(f"上次退回原因：{ticket['reject_reason']}")
    if action.detail:
        field, label, _ = action.detail
        lines.append(f"{label}：{draft[field]}")
    return "\n".join(lines)

# 构造接口参数
def action_arguments(draft: dict, action: TicketAction) -> dict:
    """从草稿构造调 MCP 工具的参数字典。

    接口只接收 ticket_id + 可选 detail 字段：
    - claim_ticket / accept_ticket：{"ticket_id": "..."}
    - resolve_ticket：{"ticket_id": "...", "resolution": "..."}
    - reject_ticket：{"ticket_id": "...", "reject_reason": "..."}

    注意：draft["ticket"]（预览用的展示字段）不参与提交，
    避免把"展示数据"和"业务参数"混在一起。
    """
    arguments = {"ticket_id": draft["ticket_id"]}
    if action.detail:
        field, _, _ = action.detail
        arguments[field] = draft[field]
    return arguments

# 人工确认
def approve_ticket_action(draft: dict) -> dict:
    """恢复中断时，只接受对当前草稿的确认或取消。

    与报修类的 human_approval 不同，工单流转的确认不支持"换成 XXX"：
    - 接单/验收的工单已经在预览时锁定了，换工单意味着重新走 prepare_ticket_action
    - 这里只判断"确认/取消"两个明确动作

    确认时生成的 submit_data 只包含接口需要的字段（operation_type + action_arguments），
    不含展示用的 ticket 摘要，保证提交内容和用户看到的一致。
    """
    decision = interrupt(draft)
    decision = decision.strip() if isinstance(decision, str) else ""
    operation_type = draft["operation_type"]
    action = TICKET_ACTIONS[operation_type]
    if decision == "取消":
        return action_update(draft, "已取消", f"已取消本次{action.label}。")
    if decision != "确认":
        # 用户输入无效指令：状态保持"等待确认"，主图会把图送回 approval 再次 interrupt
        return action_update(draft, "等待确认", "请回复“确认”或“取消”。")

    # 确认快照，只包含接口需要的字段，不含展示字段。预览里的设备、旧维修结果和状态用于人工审阅。
    update = action_update(draft, "已确认提交", f"草稿已确认，正在执行{action.label}。")
    update["submit_data"] = {"operation_type": operation_type, **action_arguments(draft, action)}
    return update

# 提交
async def submit_ticket_action(
    session: ClientSession, draft: dict, submission: dict, config: RunnableConfig, *, trace_id: str,
) -> dict:
    """提交已确认的工单动作。回执不明确时引导用户查状态。

    核心流程：
    1. 校验草稿状态必须是"已确认提交"
    2. 校验 submission 和当前草稿完全一致（防篡改）
    3. 调用 MCP 工具（工具名 = operation_type）
    4. 校验回执：ticket_id 匹配、status 匹配 result_status、其他字段匹配
    5. 回执不明时不猜结果，标为"结果待核对"，引导用户去列表查

    为什么没有"重试"？
    工单流转接口依靠 PostgreSQL 的状态条件 UPDATE 保证并发安全
    （比如接单用 WHERE status='pending'），没有幂等键。
    重试无意义——如果上次成功了，重试会因为状态不匹配而失败；
    如果上次没成功，重试也没帮上忙（因为不确定上次结果）。
    所以只给"核对提示"，让用户去列表看实际状态。
    """
    operation_type = draft["operation_type"]
    action = TICKET_ACTIONS[operation_type]

    if draft.get("status") != "已确认提交":
        return action_update(draft, "操作失败", "该工单操作需要先确认。")

    arguments = action_arguments(draft, action)

    if submission != {"operation_type": operation_type, **arguments}:
        return action_update(draft, "操作失败", "已确认的操作数据不一致，请重新确认。")

    # 流转接口依靠状态条件更新。回执丢失后优先查状态，避免把一次成功更新误判成失败。
    started = time.perf_counter()
    outcome = "结果待核对"
    try:
        response = await session.call_tool(operation_type, arguments=arguments)
        if response.is_error:
            outcome = "操作失败"
            message = tool_error_text(response) or "工单服务拒绝了本次操作。"
            return action_update(draft, outcome, f"{action.label}失败：{message}")

        # 回执校验必须同时满足：
        # 1. ticket_id 匹配
        # 2. status 是预期的 result_status
        # 3. 所有提交的字段（比如 resolution）都出现在回执里且值一致
        # 任何一项不匹配 → 视为"结果待核对"，而不是"成功"
        receipt = tool_payload(response)
        ticket = receipt.get("ticket") if isinstance(receipt, dict) else None
        if (
            isinstance(ticket, dict)
            and ticket.get("ticket_id") == arguments["ticket_id"]
            and ticket.get("status") == action.result_status
            and all(ticket.get(field) == value for field, value in arguments.items())
        ):
            outcome = "已提交"
            return action_update(
                draft, outcome, f"{action.label}成功。工单 {ticket['ticket_id']} 当前为{STATUS_LABELS[ticket['status']]}。",
            )
    except Exception:
        logger.exception("工单流转未收到回执 | operation_type=%s | ticket_id=%s", operation_type, arguments["ticket_id"])
    finally:
        logger.info(
            "ticket_action | trace_id=%s | thread_id=%s | operation_type=%s | ticket_id=%s | status=%s | duration_ms=%.2f",
            trace_id, config.get("configurable", {}).get("thread_id", "unknown"),
            operation_type, arguments["ticket_id"], outcome, (time.perf_counter() - started) * 1000,
        )

    return action_update(draft, outcome, f"{action.label}结果待核对。{reconciliation_hint(action)}")
