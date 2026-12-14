import asyncio
import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Literal
from uuid import uuid4

import psycopg2
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, StateSnapshot
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, field_validator

from service_desk.auth import (
    AccountActivationConflictError,
    activate_user_invitation,
    create_session,
    get_user_by_username,
    get_user_id_by_token,
    get_user_role,
    verify_password,
)
from service_desk.mcp_tools.api_session import ApiSession, get_api_base_url
from service_desk.mcp_tools.mcp_policy_client import mcp_server_params
from service_desk.model_observability import TRACE_HEADER, is_valid_trace_id
from service_desk.paths import DATA_DIR, POLICY_INDEX_DIR
from service_desk.query_devices import DeviceNotFoundError, DeviceOwnershipError, get_devices_by_user
from service_desk.rag.policy_qa import answer_policy_question, get_llm
from service_desk.rag.policy_qa import generate as generate_policy_answer
from service_desk.repairs.accept_reject_ticket import TicketAcceptError, accept_ticket, reject_ticket
from service_desk.repairs.append_fault import append_ticket_fault, get_ticket_faults
from service_desk.repairs.claim_ticket import TicketAlreadyClaimedError, claim_ticket
from service_desk.repairs.create_ticket import PendingTicketExistsError, create_repair_ticket
from service_desk.repairs.query_ticket import (
    get_assigned_tickets,
    get_my_tickets,
    get_pending_tickets,
    get_ticket_for_user,
)
from service_desk.repairs.resolve_ticket import TicketResolveError, resolve_ticket
from service_desk.repairs.ticket_operations import (
    RequestConflictError,
    TicketClosedError,
    TicketInputError,
    TicketNotFoundError,
    TicketOwnershipError,
)
from service_desk.workflows.service_desk_graph import (
    ROLE_READ_ONLY_TOOLS,
    build_graph as build_agent_graph,
)
from service_desk.workflows.ticket_actions import TICKET_ACTIONS, reconciliation_hint


AGENT_CHECKPOINT_PATH = DATA_DIR / "agent_checkpoints.sqlite"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """同一服务进程共享 SQLite 检查点，退出时关闭连接。"""
    AGENT_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(AGENT_CHECKPOINT_PATH)) as saver:
        await saver.setup()
        app.state.agent_checkpointer = saver
        # 每个对话线程一把锁，供消息和确认请求共用。
        app.state.agent_locks = {}
        yield


app = FastAPI(title="设备服务台 API", lifespan=lifespan)

# ==========================================
# 认证接口
# ==========================================
class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=50, description="登录账号")
    password: str = Field(..., min_length=1, max_length=100, description="登录密码")

class LoginResponse(BaseModel):
    token: str
    token_type: str = "Bearer"
    user_id: str

@app.post("/auth/login", response_model=LoginResponse)
def login(request: LoginRequest):
    """
    员工使用账号密码登录，获取 Bearer Token。
    """
    # 查用户
    user = get_user_by_username(request.username)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="账号或密码错误"
        )

    # 验密码
    if not verify_password(request.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="账号或密码错误"
        )

    # 发会话（生成 Token）
    raw_token = create_session(user["user_id"])

    # 返回给客户端（明文 Token）
    return LoginResponse(token=raw_token, user_id=user["user_id"])


# ==========================================
# 激活逻辑
# ==========================================
class ActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invitation_token: str = Field(..., min_length=1, max_length=100, description="邀请码")
    password: str = Field(..., min_length=6, max_length=100, description="设置登录密码（至少6位）")

class ActivateResponse(BaseModel):
    user_id: str
    message: str = "账号激活成功"

@app.post("/auth/activate", response_model=ActivateResponse, status_code=201)
def activate_account(request: ActivateRequest):
    """
    员工凭邀请码设置密码激活账号。
    """
    try:
        user_id = activate_user_invitation(request.invitation_token, request.password)
        return ActivateResponse(user_id=user_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except AccountActivationConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except Exception as e:
        logger.exception("激活账号发生未知异常")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="服务器内部错误") from e


# ==========================================
#  会话身份认证
# ==========================================
# 声明 Bearer 认证：解析请求头，并让 Swagger 使用 Authorize 按钮发送凭证。
bearer_auth = HTTPBearer(auto_error=False)


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_auth),
) -> str:
    """
    身份认证依赖：真实数据库会话 Token。
    """
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="缺少身份凭证或格式错误，应为 Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials

    # 直接查数据库，查不到一律 401
    user_id = get_user_id_by_token(token)
    if user_id is None:
        raise HTTPException(
            status_code=401,
            detail="无效的 Token 或会话已过期/注销",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user_id

class CurrentUserResponse(BaseModel):
    user_id: str
    role: str


@app.get("/auth/me", response_model=CurrentUserResponse)
def read_current_user(current_user_id: str = Depends(get_current_user_id)):
    role = get_user_role(current_user_id)
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="登录账号已失效，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return CurrentUserResponse(user_id=current_user_id, role=role)


# ==========================================
#  Pydantic 请求模型
# ==========================================
class CleanRequestBody(BaseModel):
    # 禁止额外字段（Extra fields not allowed）
    model_config = ConfigDict(extra='forbid')

    # 先清理，再让 Field 检查长度；其他类型交给 Pydantic 返回 422。
    @field_validator('*', mode='before')
    @classmethod
    def strip_and_check_not_empty(cls, v):
        if not isinstance(v, str):
            return v
        cleaned = v.strip()
        if not cleaned:
            raise ValueError('内容不能为空或全空格')
        return cleaned


class TicketCreateRequest(CleanRequestBody):
    device_id: str = Field(..., max_length=50, min_length=1, description="设备编号，最长50字符")
    fault_description: str = Field(..., min_length=1, max_length=500, description="清理后的故障描述，最多500字符")


class FaultAppendRequest(CleanRequestBody):
    fault_description: str = Field(..., min_length=1, max_length=500, description="要补充的故障现象")


class ResolveRequest(CleanRequestBody):
    resolution: str = Field(..., min_length=1, max_length=1000, description="维修结果描述")


class RejectRequest(CleanRequestBody):
    reject_reason: str = Field(..., min_length=1, max_length=500, description="退回原因，必填")


IdempotencyKey = Annotated[str, Header(
    alias="Idempotency-Key", min_length=1, max_length=100, pattern=r"\S",
    description="客户端生成的提交标识；同一次提交重试时保持不变",
)]


def _execute_ticket_operation(operation, *args, **kwargs):
    """
    统一的业务操作执行器（异常转 HTTP 状态码）。
    """
    try:
        # 执行真正的业务逻辑
        return operation(*args, **kwargs)
    except (DeviceNotFoundError, TicketNotFoundError) as exc:
        # 资源未找到类异常 -> 404 Not Found
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DeviceOwnershipError, TicketOwnershipError) as exc:
        # 权限或归属校验失败 -> 403 Forbidden
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (
        PendingTicketExistsError, RequestConflictError, TicketClosedError, TicketAlreadyClaimedError,
        TicketResolveError, TicketAcceptError,
    ) as exc:
        # 业务状态冲突（如设备已挂起、请求内容冲突、工单已关闭） -> 409 Conflict
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TicketInputError as exc:
        # 输入数据不合规 -> 422 Unprocessable Entity
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except psycopg2.OperationalError as exc:
        logger.exception("数据库连接异常")
        raise HTTPException(status_code=503, detail="数据库暂不可用，请稍后再试") from exc
    except Exception as exc:
        logger.exception("工单操作失败")
        raise HTTPException(status_code=500, detail="服务器内部错误") from exc

# ==========================================
#  GET 查询接口
# ==========================================
@app.get("/tickets/queue")
def list_pending_tickets(current_user_id: str = Depends(get_current_user_id)):
    """获取待接单队列，只有维修员（technician）才有权查看。"""
    role = _execute_ticket_operation(get_user_role, current_user_id)
    if role != "technician":
        raise HTTPException(status_code=403, detail="权限拒绝：只有维修员可以查看待接单队列")

    tickets = _execute_ticket_operation(get_pending_tickets)
    return {"tickets": tickets}

@app.get("/tickets/assigned")
def list_assigned_tickets(current_user_id: str = Depends(get_current_user_id)):
    """
    获取当前维修员已接的待处理工单。
    只有维修员可以访问。
    """
    role = _execute_ticket_operation(get_user_role, current_user_id)
    if role != "technician":
        raise HTTPException(status_code=403, detail="权限拒绝：只有维修员可以查看待处理工单")

    tickets = _execute_ticket_operation(get_assigned_tickets, current_user_id)
    return {"tickets": tickets}

@app.get("/tickets/me")
def list_my_tickets(current_user_id: str = Depends(get_current_user_id)):
    """
    获取当前登录用户提交的所有工单。
    不需要校验角色，只要登录了就能查自己的工单。
    """
    # 直接查询，因为已经通过 get_current_user_id 鉴权了
    tickets = _execute_ticket_operation(get_my_tickets, current_user_id)
    return {"tickets": tickets}

@app.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: str, current_user_id: str = Depends(get_current_user_id)):
    """
    根据工单编号查询工单信息。
    """
    return _execute_ticket_operation(
        get_ticket_for_user,
        ticket_id=ticket_id,
        current_user_id=current_user_id,
    )

# ==========================================
#  POST 提交报修接口
# ==========================================
@app.post("/tickets", status_code=status.HTTP_201_CREATED)
def create_ticket(
    request: TicketCreateRequest,
    request_id: IdempotencyKey,
    current_user_id: str = Depends(get_current_user_id),
):
    """
    提交设备报修单
    """
    return _execute_ticket_operation(
        create_repair_ticket,
        device_id=request.device_id,
        fault_description=request.fault_description,
        current_user_id=current_user_id,
        request_id=request_id,
    )


@app.post("/tickets/{ticket_id}/faults")
def append_fault(
    ticket_id: str,
    request: FaultAppendRequest,
    request_id: IdempotencyKey,
    current_user_id: str = Depends(get_current_user_id),
):
    """补充故障；重复现象返回已有记录，同次重试保留原 added 结果。"""
    return _execute_ticket_operation(
        append_ticket_fault, ticket_id, request.fault_description, current_user_id, request_id,
    )


@app.get("/tickets/{ticket_id}/faults")
def list_faults(ticket_id: str, current_user_id: str = Depends(get_current_user_id)):
    """报修人、接单人及待接单时的维修员可查看完整故障列表。"""
    return _execute_ticket_operation(get_ticket_faults, ticket_id, current_user_id)

# ==========================================
#  政策问答接口 (RAG)
# ==========================================
class PolicyQARequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: str = Field(..., min_length=1, description="用户问题")

    @field_validator('question')
    @classmethod
    def strip_and_check_not_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError('问题不能为空或全空格')
        return cleaned

@app.post("/policy/qa")
def ask_policy_question(
    request: PolicyQARequest,
    current_user_id: str = Depends(get_current_user_id),
    trace_header: Annotated[str | None, Header(alias=TRACE_HEADER)] = None,
):
    """
    政策问答接口（RAG）。
    根据用户问题检索政策条款并生成回答。
    """
    # 获取向量库路径
    persist_dir = str(POLICY_INDEX_DIR)
    trace_id = trace_header if is_valid_trace_id(trace_header) else str(uuid4())

    # 收集回调传回来的证据
    collected_sources = []

    # 把传进来的 chunks 格式化后塞进上面的列表
    def capture_sources(top_chunks: list[dict]):
        for idx, chunk in enumerate(top_chunks, 1):
            collected_sources.append({
                "id": idx,
                "source": chunk["metadata"]["source"],
                "section": chunk["metadata"]["section"]
            })

    try:
        answer = answer_policy_question(
            question=request.question,
            persist_dir=persist_dir,
            generate=partial(generate_policy_answer, trace_id=trace_id),
            show_evidence=capture_sources,
            trace_id=trace_id,
        )
        return {
            "answer": answer,
            "sources": collected_sources
        }
    except Exception as exc:
        logger.exception("政策问答失败 | trace_id=%s", trace_id)
        raise HTTPException(status_code=500, detail="政策问答服务暂不可用，请稍后再试") from exc

# ==========================================
#  查询本人设备接口
# ==========================================
@app.get("/devices/me")
def read_my_devices(current_user_id: str = Depends(get_current_user_id)):
    """
    查询当前登录员工名下的所有设备。
    """
    try:
        devices = get_devices_by_user(current_user_id)
        # 按契约只返回设备编号和名称
        result = [
            {"device_id": d["device_id"], "device_name": d["device_name"]}
            for d in devices
        ]
        return {"devices": result}
    except Exception as e:
        logger.exception(f"查询设备失败，用户: {current_user_id}")
        raise HTTPException(status_code=500, detail="查询设备信息失败")

# ==========================================
#  维修人员接单
# ==========================================
@app.post("/tickets/{ticket_id}/claim")
def claim_ticket_endpoint(ticket_id: str, current_user_id: str = Depends(get_current_user_id)):
    """
    维修员接单。
    只有角色为 technician 的员工才能接单。
    """
    role = _execute_ticket_operation(get_user_role, current_user_id)
    if role != "technician":
        raise HTTPException(status_code=403, detail="权限拒绝：只有维修员可以接单")

    ticket = _execute_ticket_operation(claim_ticket, ticket_id, current_user_id)
    return {"message": "接单成功", "ticket": ticket}

# ==========================================
#  提交维修结果
# ==========================================
@app.post("/tickets/{ticket_id}/resolve")
def resolve_ticket_endpoint(ticket_id: str, request: ResolveRequest, current_user_id: str = Depends(get_current_user_id)):
    """
    维修员提交维修结果。
    只有接单的维修员才能提交，且工单状态必须为处理中。
    """
    role = _execute_ticket_operation(get_user_role, current_user_id)
    if role != "technician":
        raise HTTPException(status_code=403, detail="权限拒绝：只有维修员可以提交维修结果")

    # 执行更新逻辑
    # 身份校验（是否为接单人）和状态校验（是否为处理中）都在 resolve_ticket 的 SQL 条件里
    ticket = _execute_ticket_operation(
        resolve_ticket,
        ticket_id=ticket_id,
        resolution=request.resolution,
        current_user_id=current_user_id,
    )
    return {"message": "维修结果提交成功，等待报修人验收", "ticket": ticket}

# ==========================================
#  报修人验收：通过
# ==========================================
@app.post("/tickets/{ticket_id}/accept")
def accept_ticket_endpoint(ticket_id: str, current_user_id: str = Depends(get_current_user_id)):
    """报修人通过验收，关闭工单。"""
    ticket = _execute_ticket_operation(
        accept_ticket,
        ticket_id=ticket_id,
        current_user_id=current_user_id,
    )
    return {"message": "验收通过，工单已关闭", "ticket": ticket}

# ==========================================
#  报修人验收：退回
# ==========================================
@app.post("/tickets/{ticket_id}/reject")
def reject_ticket_endpoint(ticket_id: str, request: RejectRequest, current_user_id: str = Depends(get_current_user_id)):
    """报修人退回工单，须填写退回原因。"""
    ticket = _execute_ticket_operation(
        reject_ticket,
        ticket_id=ticket_id,
        reject_reason=request.reject_reason,
        current_user_id=current_user_id,
    )
    return {"message": "已退回维修员重新处理", "ticket": ticket}

# ==========================================
# Agent HTTP 接口
# ==========================================
class AgentMessageRequest(CleanRequestBody):
    """发送一条用户消息。"""
    message: str = Field(min_length=1, max_length=2000, description="用户输入")

class AgentApprovalRequest(CleanRequestBody):
    """确认或取消当前待处理草稿。"""
    interrupt_id: str = Field(min_length=1, max_length=200, description="待确认草稿返回的中断 ID")
    action: Literal["confirm", "cancel"] = Field(description="confirm=确认提交，cancel=取消")

# 将 HTTP 动作映射成确认节点已有的指令。
_APPROVAL_ACTION_MAP = {
    "confirm": "确认",
    "cancel": "取消",
}


def _get_agent_identity(
    current_user_id: Annotated[str, Depends(get_current_user_id)],
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer_auth)],
) -> ApiSession:
    # 和 /auth/me 一样，从服务端读取实时角色。同步数据库查询由 FastAPI 在线程池执行。
    identity = read_current_user(current_user_id)
    if identity.role not in ROLE_READ_ONLY_TOOLS:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "当前账号角色暂未开放服务台对话")

    return ApiSession(
        api_base_url=get_api_base_url(),
        user_id=identity.user_id,
        role=identity.role,
        token=credentials.credentials,
    )

# 把用户信息、Token、API 地址打包，方便后续传给 MCP 子进程。
# AgentIdentity 就是它的快捷类型别名。
AgentIdentity = Annotated[ApiSession, Depends(_get_agent_identity)]

# 异步上下文管理器，用 async with 调用
# 在请求期间把所有的资源（锁、MCP 进程、图）准备好，并在请求结束后自动清理。
@asynccontextmanager
async def _locked_agent_graph(
    request: Request, identity: ApiSession,
) -> AsyncIterator[tuple[CompiledStateGraph, RunnableConfig]]:
    """用本次登录凭证构图，在同一账号的会话锁内读写检查点。"""
    # 每个账号一个线程。重新登录更换 Token 后仍能读回之前的会话。
    thread_id = f"desk:{identity.user_id}"
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    # 把锁存在 app.state 里（全局共享）。
    # 如果用户开两个浏览器标签页同时点确认，第二个请求会在这里排队等待，防止状态冲突。
    locks: dict[str, asyncio.Lock] = request.app.state.agent_locks
    lock = locks.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[thread_id] = lock

    async with lock:
        try:
            # 每次 HTTP 请求，都在底层拉起一个独立的 MCP 子进程。
            # 这保证了当前请求的 Token 只能在当前 MCP 进程里被使用，绝不可能串到别人的会话里。
            params = mcp_server_params(identity.api_base_url, identity.token)
            async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as mcp:
                await mcp.initialize()
                graph = await build_agent_graph(
                    mcp, identity.role, get_llm(), checkpointer=request.app.state.agent_checkpointer,
                )
                yield graph, config
        except Exception as exc:
            logger.exception("Agent 接口执行失败 | path=%s | user=%s", request.url.path, identity.user_id)
            raise HTTPException(
                status.HTTP_500_INTERNAL_SERVER_ERROR, "Agent 服务暂不可用，请稍后再试",
            ) from exc


def _serialize_messages(messages: Iterable[BaseMessage]) -> list[dict[str, str]]:
    """只返回用户输入和面向用户的助手文本。"""
    output = []
    for message in messages:
        if isinstance(message, HumanMessage):
            output.append({"role": "user", "content": message.text})
        elif isinstance(message, AIMessage) and not message.tool_calls and message.text.strip():
            output.append({"role": "assistant", "content": message.text})
    return output


def _public_agent_draft(draft: dict) -> dict:
    """挑出前端展示确认卡片和提交结果需要的字段。"""
    fields = (
        "status", "operation_type", "device_id", "ticket_id", "fault_description",
        "resolution", "reject_reason", "fault_id", "added",
    )
    result = {field: draft[field] for field in fields if field in draft}
    if (ticket := draft.get("ticket")) is not None:
        preview_fields = ("device_id", "fault_description", "resolution", "reject_reason")
        result["ticket"] = {field: ticket[field] for field in preview_fields if field in ticket}
    return result


def _approval_payload(interrupt: Interrupt) -> dict:
    """把图中断和草稿转换成前端确认卡片。"""
    draft = _public_agent_draft(interrupt.value)
    return {
        "interrupt_id": interrupt.id,
        "operation_type": draft.get("operation_type", "create"),
        "device_id": draft.get("device_id"),
        "ticket_id": draft.get("ticket_id"),
        "fault_description": draft.get("fault_description"),
        "resolution": draft.get("resolution"),
        "reject_reason": draft.get("reject_reason"),
        "ticket": draft.get("ticket"),
    }

_SESSION_STATUS_LABELS: dict[str, str] = {
    "idle": "空闲",
    "collecting": "收集草稿",
    "awaiting_approval": "待确认",
    "awaiting_retry": "待重试",
    "awaiting_reconciliation": "待核对",
}

def _session_status(
    draft: dict | None, has_interrupt: bool,
) -> Literal["idle", "collecting", "awaiting_approval", "awaiting_retry", "awaiting_reconciliation"]:
    """将图内草稿状态转换成前端可用的会话状态。"""
    if has_interrupt:
        return "awaiting_approval"
    draft = draft or {}
    draft_status = draft.get("status")
    is_repair = draft.get("operation_type", "create") in {"create", "append"}
    if draft_status == "已确认提交":
        # 进程可能在确认后、回执落检查点前退出。报修类可以按原请求重试，流转类先查状态。
        return "awaiting_retry" if is_repair else "awaiting_reconciliation"
    if draft_status == "提交结果待确认":
        return "awaiting_retry"
    if draft_status == "结果待核对":
        return "awaiting_reconciliation"
    if draft_status in {"收集中", "待选择报修方式", "待核验工单"}:
        return "collecting"
    return "idle"


def _session_progress(snapshot: StateSnapshot) -> dict:
    """从检查点生成状态和恢复操作，供网页刷新后直接展示。"""
    draft = snapshot.values.get("draft") or {}
    session_status = _session_status(draft, bool(snapshot.interrupts))
    recovery = None

    if session_status == "awaiting_retry":
        recovery = {
            "hint": "提交结果待确认。重试时会沿用原提交标识。",
            "actions": [
                {"label": "重试", "message": "重试"},
                {"label": "查我的报修", "message": "查我的报修"},
                {"label": "停止重试", "message": "停止重试"},
            ],
        }
    elif session_status == "awaiting_reconciliation":
        action = TICKET_ACTIONS.get(draft.get("operation_type"))
        if action is not None:
            query = "查我的报修" if action.role == "employee" else "查我的待处理工单"
            recovery = {
                "hint": reconciliation_hint(action),
                "actions": [{"label": query, "message": query}],
            }

    return {"status": session_status,
            "status_label": _SESSION_STATUS_LABELS[session_status],
            "recovery": recovery
    }


async def _run_agent_turn(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    before: StateSnapshot,
    graph_input: dict[str, list[HumanMessage]] | Command,
) -> dict:
    """运行或恢复一轮图，返回本轮助手回复和最新的待确认状态。"""
    message_count = len(before.values.get("messages", []))

    # 同步写入检查点，保证请求返回后可以从 SQLite 读回这一轮的结果。
    # 运行图（持久化同步写入）
    # durability="sync"：强制要求 LangGraph 在结束这一轮后，把状态同步落盘到 SQLite。
    # 防止服务器突然崩溃导致状态丢失。
    await graph.ainvoke(graph_input, config=config, durability="sync")
    # 运行完后，读取最新快照
    after = await graph.aget_state(config)
    # 截取本轮新增的 AI 消息
    new_messages = after.values.get("messages", [])[message_count:]
    # 组装响应
    response = {
        "thread_id": config["configurable"]["thread_id"],
        "messages": _serialize_messages(message for message in new_messages if isinstance(message, AIMessage)),
        **_session_progress(after), # 附带状态和恢复提示
    }
    if after.interrupts:
        response["approval"] = _approval_payload(after.interrupts[0])
    return response

# 发消息 / 恢复进度
# 先 aget_state 查图的状态。
# 如果 interrupts 有值（处于 interrupt 中断态），直接抛 409，禁止发新消息。必须先确认或取消。
# 如果没有中断，调用 _run_agent_turn 包装消息并运行。
@app.post("/agent/messages")
async def post_agent_message(body: AgentMessageRequest, request: Request, identity: AgentIdentity):
    """运行一轮对话，返回本轮助手回复和可能出现的待确认草稿。"""
    async with _locked_agent_graph(request, identity) as (graph, config):
        before = await graph.aget_state(config)
        if not before.interrupts:
            return await _run_agent_turn(
                graph, config, before, {"messages": [HumanMessage(content=body.message)]},
            )

    # 在 stdio 会话正常退出后抛出业务冲突，避免被 MCP 的任务组包装成 500。
    raise HTTPException(
        status.HTTP_409_CONFLICT, "存在待确认草稿，请先确认或取消后再发送新消息",
    )

# 刷新恢复
# 这里绝不调用 graph.ainvoke。只是从 SQLite 检查点里把历史和草稿读出来。
# 调用 _public_agent_draft、_approval_payload、_session_progress，把内部数据转换成前端需要的格式。
@app.get("/agent/session")
async def get_agent_session(request: Request, identity: AgentIdentity):
    """恢复当前账号的对话历史、草稿和待确认中断。"""
    async with _locked_agent_graph(request, identity) as (graph, config):
        # 页面刷新或重新登录只读检查点。只有发消息和确认请求会继续运行图。
        snapshot = await graph.aget_state(config)
        draft = snapshot.values.get("draft")
        return {
            "thread_id": config["configurable"]["thread_id"],
            "role": identity.role,
            "messages": _serialize_messages(snapshot.values.get("messages", [])),
            "draft": _public_agent_draft(draft) if draft is not None else None,
            "pending_approval": _approval_payload(snapshot.interrupts[0]) if snapshot.interrupts else None,
            **_session_progress(snapshot),
        }

# 确认/取消
# 如果前端传了一个已过期的旧 interrupt_id，或者别人试图跨会话攻击，
# current_interrupt.id == body.interrupt_id 会校验失败，抛出 409。
# 调用 Command(resume=...)，把 确认 或 取消 喂给图，图会从 interrupt 醒过来，继续往下执行。
@app.post("/agent/approval")
async def post_agent_approval(
    body: AgentApprovalRequest,
    request: Request,
    identity: AgentIdentity,
):
    """确认或取消当前账号的草稿，恢复指定的图中断。"""
    async with _locked_agent_graph(request, identity) as (graph, config):
        # 检查和恢复共用一把会话锁，重复点击会在读到新状态后返回冲突。
        before = await graph.aget_state(config)
        current_interrupt = before.interrupts[0] if before.interrupts else None
        if current_interrupt is not None and current_interrupt.id == body.interrupt_id:
            decision = _APPROVAL_ACTION_MAP[body.action]
            return await _run_agent_turn(
                graph, config, before, Command(resume={current_interrupt.id: decision}),
            )

    # 先正常退出 MCP 会话，再返回业务冲突，保留预期的 HTTP 状态码。
    raise HTTPException(status.HTTP_409_CONFLICT, "草稿已处理或已更新，请刷新会话后再试")
