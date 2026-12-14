import logging
import os
from typing import Any
from urllib.parse import quote

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from service_desk.mcp_tools.api_session import MCP_SESSION_TOKEN_ENV, get_api_base_url
from service_desk.model_observability import TRACE_HEADER, is_valid_trace_id

logger = logging.getLogger(__name__)

# 登录后的 MCP 子进程使用本次会话。
API_BASE_URL = get_api_base_url()
SESSION_TOKEN = os.getenv(MCP_SESSION_TOKEN_ENV, "")
SESSION_EXPIRED_MESSAGE = "登录会话已失效，请重新登录后重试。"
mcp = MCPServer("PolicyQA_Server")


def authorization_headers() -> dict[str, str]:
    if not SESSION_TOKEN:
        raise ToolError("缺少登录会话，请从登录后的 CLI 启动 MCP。")
    return {"Authorization": f"Bearer {SESSION_TOKEN}"}


def request_api(
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    trace_id: object = None,
    timeout: float = 10.0,
    track_submission: bool = False,
) -> Any:
    """发送带当前会话身份的 API 请求。"""
    headers = authorization_headers()
    if is_valid_trace_id(trace_id):
        headers[TRACE_HEADER] = trace_id

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(method, f"{API_BASE_URL}{path}", json=payload, headers=headers)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        if status_code == 401:
            raise ToolError(SESSION_EXPIRED_MESSAGE) from exc

        message = f"服务台 API 请求失败（HTTP {status_code}）。"
        # 流转请求可能已写入，只是网关或服务端没能返回成功回执。
        if track_submission and status_code >= 500:
            return {"submission_outcome": "unknown", "detail": message}
        if 400 <= status_code < 500:
            try:
                data = exc.response.json()
            except ValueError:
                data = {}
            if isinstance(data, dict) and isinstance(data.get("detail"), str) and data["detail"]:
                message = data["detail"]
        raise ToolError(message) from exc
    except httpx.RequestError as exc:
        logger.warning("未收到服务台 API 响应 | method=%s | path=%s | error=%s", method, path, exc)
        if track_submission:
            return {"submission_outcome": "unknown", "detail": "未收到服务台 API 的响应。"}
        raise ToolError("未收到服务台 API 的响应。") from exc

    try:
        return response.json()
    except ValueError as exc:
        if track_submission:
            return {"submission_outcome": "unknown", "detail": "工单流转回执格式无法解析。"}
        raise ToolError("服务台 API 的响应格式无法解析。") from exc


# 只读工具
@mcp.tool()
def ask_policy(question: str, ctx: Context) -> dict[str, Any]:
    """查询报修、接单与验收、设备借还交接、故障码和首次响应规则，返回回答及来源。实时进度须查工单。"""
    trace_id = (ctx.request_context.meta or {}).get("trace_id")
    data = request_api("POST", "/policy/qa", payload={"question": question}, trace_id=trace_id, timeout=90.0)
    return {"answer": data.get("answer", "未能获取到答案。"), "sources": data.get("sources", [])}


@mcp.tool()
def get_ticket_status(ticket_id: str) -> dict[str, Any]:
    """
    根据工单编号查询本人报修的进度。
    pending 为待接单，in_progress 为处理中，awaiting_acceptance 为待验收，closed 为已关闭。
    """
    data = request_api("GET", f"/tickets/{quote(ticket_id, safe='')}")
    return {"ticket_id": data.get("ticket_id"), "status": data.get("status")}


@mcp.tool()
def list_my_devices() -> list[dict[str, Any]]:
    """查询当前员工名下的设备，包括设备编号和名称。"""
    return request_api("GET", "/devices/me").get("devices", [])


@mcp.tool()
def list_my_tickets() -> list[dict[str, Any]]:
    """查询当前登录人提交的所有报修工单，包含全部状态。"""
    return request_api("GET", "/tickets/me")["tickets"]


@mcp.tool()
def get_ticket_faults(ticket_id: str) -> list[dict[str, Any]]:
    """查看工单的初始故障和补充故障。报修人、接单人及待接单时的维修员可查看。"""
    return request_api("GET", f"/tickets/{quote(ticket_id, safe='')}/faults")


@mcp.tool()
def list_pending_tickets() -> list[dict[str, Any]]:
    """供维修员查看公共待接单队列。"""
    return request_api("GET", "/tickets/queue")["tickets"]


@mcp.tool()
def list_assigned_tickets() -> list[dict[str, Any]]:
    """供维修员查看自己接单后仍在处理的工单，包含返工单及其退回原因。"""
    return request_api("GET", "/tickets/assigned")["tickets"]


# 新建报修和补充故障支持通过原提交标识恢复回执。
# 显式启用时，只丢弃本进程收到的第一份成功回执。
lost_receipt_simulation = iter([True] if os.getenv("MCP_TEST_DROP_WRITE_RECEIPT") == "1" else [])


def post_repair_change(
    path: str, payload: dict[str, Any], request_id: str, resource: str,
) -> dict[str, Any]:
    headers = authorization_headers()
    headers["Idempotency-Key"] = request_id

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.post(f"{API_BASE_URL}{path}", json=payload, headers=headers)

            if response.status_code == 401:
                # 本次身份校验失败，之前使用同一提交标识的请求可能已经落库。
                return {"submission_outcome": "authentication_required", "detail": SESSION_EXPIRED_MESSAGE}
            if response.status_code == 409:
                raise ToolError(response.json().get("detail") or "提交冲突，请核对工单状态。")
            elif response.status_code == 403:
                raise ToolError(f"权限拒绝：该{resource}不在您名下。")
            elif response.status_code == 404:
                raise ToolError(f"{resource}不存在。")

            response.raise_for_status()
            if next(lost_receipt_simulation, False):
                logger.info("模拟丢失已成功提交的工单回执，提交标识: %s", request_id)
                return {"submission_outcome": "unknown", "detail": "模拟工单回执丢失。"}
            try:
                return response.json()
            except ValueError:
                return {"submission_outcome": "unknown", "detail": "工单回执格式无法解析。"}

    except httpx.HTTPStatusError as e:
        if e.response.status_code >= 500:
            return {"submission_outcome": "unknown", "detail": "工单服务返回错误。"}
        raise ToolError(f"提交请求失败（HTTP {e.response.status_code}）。") from e
    except httpx.RequestError as e:
        logger.error(f"无法连接到 API: {e}")
        return {"submission_outcome": "unknown", "detail": "未收到工单服务的响应。"}


@mcp.tool()
def create_repair_ticket(device_id: str, fault_description: str, request_id: str) -> dict[str, Any]:
    """在人工确认后创建报修工单。"""
    logger.info("创建工单，设备: %s，提交标识: %s", device_id, request_id)
    return post_repair_change(
        "/tickets", {"device_id": device_id, "fault_description": fault_description}, request_id, "设备"
    )


@mcp.tool()
def append_repair_fault(ticket_id: str, fault_description: str, request_id: str) -> dict[str, Any]:
    """在人工确认后为已有工单补充故障。"""
    logger.info("补充故障，工单: %s，提交标识: %s", ticket_id, request_id)
    return post_repair_change(
        f"/tickets/{quote(ticket_id, safe='')}/faults", {"fault_description": fault_description}, request_id, "工单"
    )


# 工单流转工具
@mcp.tool()
def claim_ticket(ticket_id: str) -> dict[str, Any]:
    """维修员接单，将工单从待接单变为处理中。"""
    return request_api("POST", f"/tickets/{quote(ticket_id, safe='')}/claim", track_submission=True)


@mcp.tool()
def resolve_ticket(ticket_id: str, resolution: str) -> dict[str, Any]:
    """接单维修员填写维修结果，将工单推进到待验收。"""
    return request_api(
        "POST", f"/tickets/{quote(ticket_id, safe='')}/resolve",
        payload={"resolution": resolution}, track_submission=True,
    )


@mcp.tool()
def accept_ticket(ticket_id: str) -> dict[str, Any]:
    """报修人验收通过后关闭工单。"""
    return request_api("POST", f"/tickets/{quote(ticket_id, safe='')}/accept", track_submission=True)


@mcp.tool()
def reject_ticket(ticket_id: str, reject_reason: str) -> dict[str, Any]:
    """报修人填写退回原因，工单回到原维修员的处理中列表。"""
    return request_api(
        "POST", f"/tickets/{quote(ticket_id, safe='')}/reject",
        payload={"reject_reason": reject_reason}, track_submission=True,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
