import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import logging
from unittest.mock import AsyncMock, MagicMock
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langchain_core.messages import HumanMessage

from service_desk.workflows import policy_draft_graph

class FakeCallToolResult:
    """模拟 MCP 的返回结果对象"""
    def __init__(self, is_error=False, content=None, structured_content=None):
        self.is_error = is_error
        self.isError = is_error
        self.content = content or []
        self.structured_content = structured_content
        self.structuredContent = structured_content


def repair_logs(caplog):
    return [
        record.message for record in caplog.records
        if record.name == policy_draft_graph.logger.name
        and record.message.startswith(("query_execute |", "submit_execute |"))
    ]


@pytest.mark.asyncio
async def test_append_fault_ticket_closed_after_preview(caplog):
    """
    测试用例: 工单在预览后关闭
    流程：查询时返回 pending -> 确认 -> 写入时返回 closed -> 重试 -> 状态仍为提交失败
    """
    caplog.set_level(logging.INFO, logger=policy_draft_graph.logger.name)
    # ==========================================
    # 1. 准备 Mock 数据
    # ==========================================
    # 模拟 MCP Session
    mock_session = AsyncMock()

    # 动态设置 mock 返回
    async def mock_call_tool(tool_name, arguments):
        if tool_name == "get_ticket_status":
            # 首次查询，返回待处理
            return FakeCallToolResult(
                structured_content={"result": {"ticket_id": "T-001", "status": "pending"}}
            )
        elif tool_name == "append_repair_fault":
            # 模拟写入失败（工单被关）
            return FakeCallToolResult(
                is_error=True,
                content=[MagicMock(text="工单已关闭，无法补充故障。")]
            )
        return FakeCallToolResult()
    
    # 用 side_effect 把这个假的 call_tool 函数挂载到 mock_session 上
    mock_session.call_tool.side_effect = mock_call_tool

    # 初始化图和 Checkpointer
    mock_llm = MagicMock()
    mock_llm_with_tools = MagicMock()
    checkpointer = InMemorySaver()

    # 构建图 (无需真正的大模型，因为在这个分支里根本没有调大模型)
    app = policy_draft_graph.build_graph(mock_session, mock_llm_with_tools, mock_llm, checkpointer)
    
    # ==========================================
    # 2. 构造初始状态 (模拟用户选择“补充”)
    # ==========================================
    config = {"configurable": {"thread_id": "test_thread_closed"}}
    initial_draft = {
        "operation_type": "append",
        "ticket_id": "T-001",
        "fault_description": "屏幕碎了",
        "status": "待核验工单"
    }
    
    # 初始输入
    inputs = {
        "trace_id": "test-trace-123",
        "draft": initial_draft,
        "messages": [HumanMessage(content="给工单 T-001 补充故障：屏幕碎了")]
    }

    # ==========================================
    # 3. 第一轮：进入图，核验工单，触发 interrupt
    # ==========================================
    # 运行到 interrupt 会挂起
    async for _ in app.astream(inputs, config):
        pass

    # 此时应该处于中断状态
    state_info = await app.aget_state(config)
    assert len(state_info.interrupts) == 1, "图必须恰好处于一个中断状态"
    interrupt_val = state_info.interrupts[0].value
    assert interrupt_val["ticket_id"] == "T-001"
    assert interrupt_val["fault_description"] == "屏幕碎了"

    # ==========================================
    # 4. 第二轮：用户确认 (Resume)，触发写入，但返回报错
    # ==========================================
    async for _ in app.astream(Command(resume="确认"), config):
        pass

    # 检查状态
    state_info = await app.aget_state(config)
    assert state_info.values["draft"]["status"] == "提交失败", "工单已关闭，状态应为提交失败"    
    last_msg = state_info.values["messages"][-1]
    assert "工单已关闭" in last_msg.content
    calls_before_retry = mock_session.call_tool.await_args_list.copy()
    assert len(calls_before_retry) == 2 # 一次查询，一次写入
    logs_before_retry = repair_logs(caplog)
    assert [log.split(" | ", 1)[0] for log in logs_before_retry] == ["query_execute", "submit_execute"]
    assert "result=pending |" in logs_before_retry[0]
    assert "status=提交失败 |" in logs_before_retry[1]
    assert all("trace_id=test-trace-123 |" in log for log in logs_before_retry)

    # ==========================================
    # 5. 第三轮：用户输入“重试”
    # ==========================================
    # 根据我们的图逻辑，状态是“提交失败”时，输入重试会直接走到 report_submit_status，然后结束
    retry_inputs = {"messages": [HumanMessage(content="重试")]}
    async for _ in app.astream(retry_inputs, config):
        pass

    # 检查状态和调用次数
    state_info = await app.aget_state(config)
    assert state_info.values["draft"]["status"] == "提交失败", "重试后状态依然应是提交失败"
    calls_after_retry = mock_session.call_tool.await_args_list
    assert calls_after_retry == calls_before_retry, "重试绝不应该产生任何新的 MCP 调用"
    assert repair_logs(caplog) == logs_before_retry
    
@pytest.mark.asyncio
async def test_append_fault_drop_receipt_and_retry(caplog):
    """
    测试用例 2: 补充故障后丢回执，再用原标识恢复
    流程：查询 pending -> 确认 -> 写入超时(抛异常) -> 重试 -> 写入成功
    """
    caplog.set_level(logging.INFO, logger=policy_draft_graph.logger.name)

    mock_session = AsyncMock()
    call_history = []
    
    async def mock_call_tool(tool_name, arguments):
        call_history.append((tool_name, arguments))
        
        if tool_name == "get_ticket_status":
            return FakeCallToolResult(
                structured_content={"result": {"ticket_id": "T-001", "status": "pending"}}
            )
        elif tool_name == "append_repair_fault":
            # 第一次写入模拟网络超时抛异常，第二次成功
            if len([c for c in call_history if c[0] == "append_repair_fault"]) == 1:
                raise RuntimeError("模拟网络超时，未收到回执")
            else:
                return FakeCallToolResult(
                    structured_content={"result": {"ticket_id": "T-001", "fault_id": "F-001", "added": True}}
                )
        return FakeCallToolResult()

    mock_session.call_tool.side_effect = mock_call_tool

    mock_llm = MagicMock()
    mock_llm_with_tools = MagicMock()
    checkpointer = InMemorySaver()
    app = policy_draft_graph.build_graph(mock_session, mock_llm_with_tools, mock_llm, checkpointer)
    
    config = {"configurable": {"thread_id": "test_thread_drop_receipt"}}
    trace_id = "test-trace-drop-receipt"
    initial_draft = {
        "operation_type": "append",
        "ticket_id": "T-001",
        "fault_description": "键盘失灵",
        "status": "待核验工单"
    }
    inputs = {
        "trace_id": trace_id,
        "draft": initial_draft,
        "messages": [HumanMessage(content="给工单 T-001 补充故障：键盘失灵")]
    }

    # 1. 第一轮：核验工单 -> interrupt
    async for _ in app.astream(inputs, config):
        pass
    
    state_info = await app.aget_state(config)
    assert len(state_info.interrupts) == 1

    # 2. 第二轮：确认 -> 执行提交 -> 抛异常变成待确认
    async for _ in app.astream(Command(resume="确认"), config):
        pass
    
    state_info = await app.aget_state(config)
    assert state_info.values["draft"]["status"] == "提交结果待确认"
    logs_before_retry = repair_logs(caplog)
    assert [log.split(" | ", 1)[0] for log in logs_before_retry] == ["query_execute", "submit_execute"]
    assert "status=提交结果待确认 |" in logs_before_retry[1]
    
    # 此时应该有一次查，一次写（抛异常），共两次调用
    assert len(call_history) == 2
    first_write_args = call_history[1][1]
    assert first_write_args["ticket_id"] == "T-001"
    assert first_write_args["fault_description"] == "键盘失灵"
    assert "request_id" in first_write_args

    # 3. 第三轮：输入“重试” -> 成功
    async for _ in app.astream({"messages": [HumanMessage(content="重试")]}, config):
        pass

    state_info = await app.aget_state(config)
    assert state_info.values["draft"]["status"] == "已提交", "重试成功后状态应为已提交"
    assert state_info.values["draft"]["fault_id"] == "F-001", "应保存返回的 fault_id"
    assert state_info.values["trace_id"] == trace_id

    logs = repair_logs(caplog)
    assert [log.split(" | ", 1)[0] for log in logs] == ["query_execute", "submit_execute", "submit_execute"]
    assert logs[:2] == logs_before_retry
    assert "ticket_id=T-001 | result=pending |" in logs[0]
    assert "status=已提交 |" in logs[2]
    for log in logs:
        assert f"trace_id={trace_id} |" in log
        assert "thread_id=test_thread_drop_receipt |" in log
        assert float(log.rsplit("duration_ms=", 1)[-1]) >= 0
    for log in logs[1:]:
        assert f"request_id={first_write_args['request_id']} |" in log
        assert "operation_type=append |" in log

    # 此时应该有三次调用（最后两次是写）
    assert len(call_history) == 3
    second_write_args = call_history[2][1]
    
    #  最关键：两次写调用的参数（包括 request_id）必须完全相同！
    assert second_write_args == first_write_args, "重试必须使用和第一次完全一致的参数（含 request_id）"

    # 检查最后的用户回复
    last_msg = state_info.values["messages"][-1]
    assert "补充故障成功" in last_msg.content
    assert "F-001" in last_msg.content   

if __name__ == "__main__":
    # -s 表示允许打印 print 日志，-v 表示详细输出
    raise SystemExit(pytest.main([__file__, "-s", "-v", "-o", "asyncio_default_fixture_loop_scope=function"]))
