from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    from langchain_core.messages import AIMessage

# 定义 HTTP Header 的键名
TRACE_HEADER = "X-Trace-ID"

# 校验函数
# 利用正则表达式，确保传进来的 trace_id 只能是字母、数字、下划线、中划线和点，且长度在 1~128 之间。防止恶意字符污染日志。
def is_valid_trace_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", value) is not None

# 因为 yield 只能往外抛出一个对象，我们通过 yield call 把这个空盒子交给业务代码。
# 业务代码拿到大模型结果后，塞进 call.response。这样外层的 finally 才能拿到大模型的用量数据。
@dataclass
class ModelCall:
    response: AIMessage | None = None

# @contextmanager 是把一个生成器变成了支持 with 语法的上下文管理器。
@contextmanager
def observe_model_call(
    logger: logging.Logger,
    *,
    trace_id: str,
    stage: str,
    thread_id: str = "unknown",
) -> Iterator[ModelCall]:
    call = ModelCall()
    started = time.perf_counter() # 初始化计时器
    status = "error" # 默认状态记为 error
    try:
        yield call # 函数暂停，把控制权交还给业务代码，执行大模型请求
        # 如果成功，回到 yield 下面，执行 status = "success"，然后进入 finally 打日志。
        # 如果抛出异常，直接跳到 finally 打日志（此时状态依然是 error），打完日志后，异常会继续向外抛出。
        status = "success"
    finally:
        duration_ms = (time.perf_counter() - started) * 1000
        usage = getattr(call.response, "usage_metadata", None) or {}
        logger.info(
            "model_execute | trace_id=%s | thread_id=%s | stage=%s | status=%s | "
            "duration_ms=%.2f | input_tokens=%s | output_tokens=%s | total_tokens=%s",
            trace_id, thread_id, stage, status, duration_ms,
            usage.get("input_tokens", "unknown"), usage.get("output_tokens", "unknown"),
            usage.get("total_tokens", "unknown"),
        )
