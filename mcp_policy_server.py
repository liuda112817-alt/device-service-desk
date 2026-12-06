import os
import logging
import httpx
from dotenv import load_dotenv
from typing import Dict, Any, List
from urllib.parse import quote
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from model_observability import TRACE_HEADER, is_valid_trace_id

load_dotenv()
logger = logging.getLogger(__name__)

# 从环境变量读取配置
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8001")
MCP_API_TOKEN = os.getenv("MCP_API_TOKEN")
# 显式启用时，只丢弃本进程收到的第一份成功回执。
lost_receipt_simulation = iter([True] if os.getenv("MCP_TEST_DROP_WRITE_RECEIPT") == "1" else [])

# 初始化 MCP 服务端
mcp = MCPServer("PolicyQA_Server")

@mcp.tool()
def ask_policy(question: str, ctx: Context) -> Dict[str, Any]:
    """
    设备服务台政策问答助手。
    适用于回答关于设备报修、设备借用、设备归还等相关的公司政策和规则问题。
    """
    logger.info(f"接收到 MCP 工具调用，准备请求 API，问题: {question}")

    url = f"{API_BASE_URL}/policy/qa"
    headers = {
        "Authorization": f"Bearer {MCP_API_TOKEN or 'dev-token-u001'}",
        "Content-Type": "application/json"
    }
    trace_id = (ctx.request_context.meta or {}).get("trace_id")
    if is_valid_trace_id(trace_id):
        headers[TRACE_HEADER] = trace_id
    payload = {"question": question}

    try:
        # 设置合理的超时时间（比如 30 秒，因为大模型生成可能较慢）
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, json=payload, headers=headers)

            # 如果状态码不是 200，抛出异常
            response.raise_for_status()

            data = response.json()
            logger.info("API 请求成功，返回结果。")

            # 返回给 Inspector / Agent
            return {
                "answer": data.get("answer", "未能获取到答案。"),
                "sources": data.get("sources", [])
            }
    except httpx.HTTPStatusError as e:
        logger.error(f"API 返回错误状态码: {e.response.status_code}, 详情: {e.response.text}")
        # 抛出异常，MCP 框架会自动把错误信息以 isError=True 返回给 Inspector
        raise RuntimeError(f"FastAPI 报错: HTTP {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        logger.error(f"无法连接到 API: {e}")
        raise RuntimeError(f"无法连接到后端 API ({url})，请检查 FastAPI 是否已启动。")
    except Exception as e:
        logger.exception("调用政策问答工具时发生未知异常")
        raise RuntimeError(f"工具调用失败: {str(e)}")

@mcp.tool()
def get_ticket_status(ticket_id: str) -> Dict[str, Any]:
    """
    根据工单编号查询当前状态。pending 表示待处理，closed 表示已关闭。
    适用于用户询问某张报修单的状态或进度时。
    """
    if not MCP_API_TOKEN:
        raise ToolError("工单查询缺少身份凭证，请检查 MCP_API_TOKEN 配置。")

    logger.info(f"接收到 MCP 工具调用，查询工单状态，工单号: {ticket_id}")

    # 复用配置好的 API 地址和凭证
    url = f"{API_BASE_URL}/tickets/{quote(ticket_id, safe='')}"
    headers = {
        "Authorization": f"Bearer {MCP_API_TOKEN}",
        "Content-Type": "application/json"
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, headers=headers)

            if response.status_code == 401:
                raise ToolError("身份凭证无效，无法查询工单。")
            elif response.status_code == 403:
                raise ToolError("权限拒绝：您无权查看该工单。")
            elif response.status_code == 404:
                raise ToolError("工单不存在：未找到该编号的工单。")
            elif response.status_code != 200:
                raise ToolError(f"查询失败，API 返回错误码: {response.status_code}")
            
            data = response.json()

            # 按契约只返回 ticket_id 和 status
            return {
                "ticket_id": data.get("ticket_id"),
                "status": data.get("status")
            }
    except httpx.RequestError as e:
        logger.error(f"无法连接到 API: {e}")
        raise ToolError("无法连接到工单服务，请稍后再试。") from e

@mcp.tool()
def list_my_devices() -> List[Dict[str, Any]]:
    """
    查询当前员工名下的所有设备信息。
    当用户问及“我有哪些设备”、“我的显示器编号是多少”等问题时，请调用此工具。
    """
    logger.info("接收到 MCP 工具调用，查询当前用户设备列表")

    url = f"{API_BASE_URL}/devices/me"
    headers = {
        "Authorization": f"Bearer {MCP_API_TOKEN}",
        "Content-Type": "application/json"
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()

            data = response.json()
            devices = data.get("devices", [])
            logger.info(f"查询成功，共找到 {len(devices)} 台设备")
            return devices
    except httpx.HTTPStatusError as e:
        logger.error(f"API 返回错误: {e.response.status_code}")
        raise RuntimeError(f"获取设备列表失败，API 返回错误码: {e.response.status_code}")
    except Exception as e:
        logger.error(f"请求设备接口失败: {e}")
        raise RuntimeError(f"无法获取设备列表: {str(e)}")

def post_repair_change(path: str, payload: Dict[str, Any], request_id: str, resource: str) -> Dict[str, Any]:
    if not MCP_API_TOKEN:
        raise ToolError("提交报修缺少身份凭证，请检查 MCP_API_TOKEN 配置。")

    headers = {
        "Authorization": f"Bearer {MCP_API_TOKEN}",
        "Idempotency-Key": request_id,
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.post(f"{API_BASE_URL}{path}", json=payload, headers=headers)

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
def create_repair_ticket(device_id: str, fault_description: str, request_id: str) -> Dict[str, Any]:
    """在人工确认后创建报修工单。"""
    logger.info("创建工单，设备: %s，提交标识: %s", device_id, request_id)
    return post_repair_change(
        "/tickets", {"device_id": device_id, "fault_description": fault_description}, request_id, "设备"
    )


@mcp.tool()
def append_repair_fault(ticket_id: str, fault_description: str, request_id: str) -> Dict[str, Any]:
    """在人工确认后为已有工单补充故障。"""
    logger.info("补充故障，工单: %s，提交标识: %s", ticket_id, request_id)
    return post_repair_change(
        f"/tickets/{quote(ticket_id, safe='')}/faults", {"fault_description": fault_description}, request_id, "工单"
    )

if __name__ == "__main__":
    mcp.run(transport="stdio")
