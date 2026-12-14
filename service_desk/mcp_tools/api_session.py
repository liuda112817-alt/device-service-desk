import asyncio
import getpass
import os
import warnings
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv

from service_desk.paths import ENV_FILE


# 仅用于 CLI 启动 MCP 子进程时传递本次登录的会话。
MCP_SESSION_TOKEN_ENV = "SERVICE_DESK_MCP_SESSION_TOKEN"

# frozen=True：让它变成不可变对象
@dataclass(frozen=True)
class ApiSession:
    api_base_url: str
    user_id: str
    role: str
    token: str = field(repr=False) # repr=False 保证在打印对象时，Token 会变成一串星号或隐藏


def get_api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8001").rstrip("/")


def _read_password() -> str:
    """安全读取密码，如果终端不支持隐式输入则抛出异常"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass(" 请输入密码：")


async def open_api_session() -> ApiSession | None:
    """通过交互式登录获取真实会话。"""
    load_dotenv(ENV_FILE)
    base_url = get_api_base_url()

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # 交互式获取账号和密码
            username = (await asyncio.to_thread(input, " 请输入登录账号（回车退出）：")).strip()
            if not username:
                return None

            password = await asyncio.to_thread(_read_password)

            # 发起登录请求
            response = await client.post(
                f"{base_url}/auth/login",
                json={"username": username, "password": password},
            )

            if response.status_code == 401:
                print(" 登录失败：账号或密码错误。", flush=True)
                return None
            if response.status_code == 422:
                print(" 登录失败：请输入符合长度要求的账号和密码。", flush=True)
                return None

            response.raise_for_status()

            login_data = response.json()
            token = login_data["token"]
            identity_response = await client.get(
                f"{base_url}/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            identity_response.raise_for_status()
            identity = identity_response.json()
            if identity["user_id"] != login_data["user_id"] or not isinstance(identity["role"], str):
                raise ValueError("身份服务返回的会话信息无效")

            return ApiSession(
                api_base_url=base_url,
                user_id=identity["user_id"],
                role=identity["role"],
                token=token,
            )
    except (EOFError, getpass.GetPassWarning):
        print(" 请在支持隐式输入密码的终端运行。", flush=True)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            print(" 登录会话已失效，请重新登录。", flush=True)
        else:
            print(f" 身份服务返回 HTTP {exc.response.status_code}，请检查 FastAPI 服务。", flush=True)
    except (httpx.RequestError, httpx.InvalidURL):
        print(" 无法连接身份服务，请检查 API_BASE_URL 和 FastAPI 服务。", flush=True)
    except (KeyError, ValueError, TypeError):
        print(" 身份服务响应或凭证格式有误，请检查配置。", flush=True)
    return None
