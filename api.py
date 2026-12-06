import os
import logging
from functools import partial
from typing import Annotated
from uuid import uuid4

import psycopg2
from fastapi import FastAPI, HTTPException, status, Depends, Header
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator
from query_ticket import get_ticket_for_user
from create_ticket import create_repair_ticket, PendingTicketExistsError, RequestConflictError
from query_devices import DeviceNotFoundError, DeviceOwnershipError
from append_fault import append_ticket_fault, get_ticket_faults
from ticket_operations import (
    TicketInputError, TicketNotFoundError, TicketOwnershipError, TicketClosedError,
)
from model_observability import TRACE_HEADER, is_valid_trace_id
from policy_qa import answer_policy_question, generate as generate_policy_answer
from query_devices import get_devices_by_user

app = FastAPI(title="设备服务台 API")
logger = logging.getLogger(__name__)


# ==========================================
#  身份验证替身 (Dev Stub)
# ==========================================
# 声明 Bearer 认证：解析请求头，并让 Swagger 使用 Authorize 按钮发送凭证。
bearer_auth = HTTPBearer(auto_error=False)


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_auth),
) -> str:
    """
    用本地开发 token 映射员工标识，供两个测试用户调用接口。
    HTTPBearer 只负责解析凭证；凭证是否有效仍由这里判断。
    """
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="缺少身份凭证或格式错误，应为 Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials
    
    # 根据 Token 判断身份（本地开发专用的极简逻辑）
    if token == "dev-token-u001":
        return "U001"
    elif token == "dev-token-u002":
        return "U002"
    else:
        raise HTTPException(
            status_code=401,
            detail="无效的 Token",
            headers={"WWW-Authenticate": "Bearer"},
        )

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
    except (PendingTicketExistsError, RequestConflictError, TicketClosedError) as exc:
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
    """查看本人工单的完整故障列表，包括初始故障。"""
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
    persist_dir = os.path.join(os.path.dirname(__file__), "data", "policy_chroma")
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
