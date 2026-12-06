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


TRACE_HEADER = "X-Trace-ID"


def is_valid_trace_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", value) is not None


@dataclass
class ModelCall:
    response: AIMessage | None = None


@contextmanager
def observe_model_call(
    logger: logging.Logger,
    *,
    trace_id: str,
    stage: str,
    thread_id: str = "unknown",
) -> Iterator[ModelCall]:
    call = ModelCall()
    started = time.perf_counter()
    status = "error"
    try:
        yield call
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
