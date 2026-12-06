import os
import sys
import json
import asyncio
import logging
from typing import Literal, NotRequired
from uuid import uuid4
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_policy_client import READ_ONLY_TOOL_NAMES
from model_observability import observe_model_call
from policy_qa import get_llm

# LangGraph 核心组件
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import ToolMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
# ==========================================
# 构建 LangGraph
# ==========================================

logger = logging.getLogger(__name__)


class PolicyState(MessagesState):
    trace_id: NotRequired[str]


def build_graph(session: ClientSession, llm_with_tools):
    """
    将 MCP Session 和 LLM 传入图构建函数，让节点可以闭包访问
    """
    # 定义模型判断节点
    async def call_model(state: PolicyState, config: RunnableConfig):
        trace_id = str(uuid4())
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        with observe_model_call(logger, trace_id=trace_id, stage="policy_decision", thread_id=thread_id) as call:
            call.response = await llm_with_tools.ainvoke(state["messages"])
        # 只返回新增的消息，MessagesState 会自动追加
        return {"messages": [call.response], "trace_id": trace_id}
    
    # 定义工具执行节点
    async def execute_tools(state: PolicyState):
        # 获取模型最后一次的回复（里面包含了 tool_calls）
        last_message = state["messages"][-1]
        tool_messages = []

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name not in READ_ONLY_TOOL_NAMES:
                tool_messages.append(ToolMessage(content="当前模型工具流程只允许查询。", tool_call_id=tool_call_id))
                continue

            print(f"  -> [图节点] 执行工具: {tool_name}，参数: {tool_args}")
            try:
                if tool_name == "ask_policy":
                    result = await session.call_tool(tool_name, arguments=tool_args, meta={"trace_id": state["trace_id"]})
                else:
                    result = await session.call_tool(tool_name, arguments=tool_args)

                is_error = getattr(result, "is_error", getattr(result, "isError", False))
                if is_error:
                    err_text = "\n".join([c.text for c in result.content if hasattr(c, "text")])
                    content = json.dumps({"error": err_text}, ensure_ascii=False)
                    print(f"  工具失败: {err_text}")
                else:
                    structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
                    if structured and "result" in structured:
                        content = json.dumps(structured["result"], ensure_ascii=False)
                        print(f"  工具成功: {content}")
                    else:
                        content = "".join([c.text for c in result.content if hasattr(c, "text")])
            except Exception as e:
                content = json.dumps({"error": str(e)}, ensure_ascii=False)
                print(f"  工具异常: {e}")
            
            tool_messages.append(ToolMessage(content=content, tool_call_id=tool_call_id))
        return {"messages": tool_messages}
    
    # 定义生成最终答复节点
    async def generate_response(state: PolicyState, config: RunnableConfig):
        # 此时 messages 里包含了用户的提问、AI 的 tool_calls、以及工具的返回结果
        # 为了强制模型生成自然语言，不再陷入死循环，使用 tool_choice="none"
        trace_id = state["trace_id"]
        thread_id = config.get("configurable", {}).get("thread_id", "unknown")
        with observe_model_call(logger, trace_id=trace_id, stage="policy_response", thread_id=thread_id) as call:
            call.response = await llm_with_tools.ainvoke(state["messages"], tool_choice="none")
        return {"messages": [call.response]}
    
    # 定义条件边（路由逻辑）
    def route_after_model(state: PolicyState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        # 如果模型有工具调用，走 tools 节点；否则直接结束。
        # 注意：如果是普通打招呼或者缺少工单号追问，这里会直接走向 END。
        if last_message.tool_calls:
            return "tools"
        return "__end__"

    # ==========================================
    #  组装图
    # ==========================================
    workflow = StateGraph(PolicyState)

    # 添加节点
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", execute_tools)
    workflow.add_node("respond", generate_response)

    # 设置入口点
    workflow.set_entry_point("agent")

    # 设置条件边
    workflow.add_conditional_edges(
        "agent",
        route_after_model,
        {
            "tools": "tools",
            "__end__": END
        }
    )

    # 工具执行完后，必定去生成最终答复
    workflow.add_edge("tools", "respond")
    # 答复生成完后，结束
    workflow.add_edge("respond", END)

    # 编译图，带上内存记忆
    memory = InMemorySaver()
    return workflow.compile(checkpointer=memory)

# ==========================================
# 主运行逻辑
# ==========================================
async def main():
    server_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_policy_server.py")
    server_params = StdioServerParameters(command=sys.executable, args=[server_script])

    print(" 启动 MCP 服务端...")
    # 我们必须在整个生命周期内保持 MCP session 打开
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 获取工具
            tools_response = await session.list_tools()
            langchain_tools = []
            for tool in tools_response.tools:
                if tool.name not in READ_ONLY_TOOL_NAMES:
                    continue
                schema = getattr(tool, "input_schema", getattr(tool, "inputSchema", {}))
                langchain_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description.strip(),
                        "parameters": schema
                    }
                })
            
            llm = get_llm()
            llm_with_tools = llm.bind_tools(langchain_tools)

            # 构建图
            app = build_graph(session=session, llm_with_tools=llm_with_tools)

            # 配置会话ID（只要 thread_id 相同，LangGraph 就会帮你接续上下文）
            config = {"configurable": {"thread_id": "session_001"}}

            # ==========================================
            # 执行多轮对话
            # ==========================================
            user_inputs = [
                "我名下有哪些设备？",       # 预期：调用 list_my_devices
                "查一下工单 T001 的进度",   # 预期：调用 get_ticket_status
            ]

            for turn, user_text in enumerate(user_inputs, 1):
                print("\n" + "="*60)
                print(f" 第 {turn} 轮对话")
                print(f" 用户: {user_text}")

                # 调用图
                # 我们只需要把最新的 HumanMessage 传进去，历史记录由 Saver 自动注入
                inputs = {"messages": [HumanMessage(content=user_text)]}

                async for event in app.astream(inputs, config=config):
                    # 遍历图的事件流
                    for node_name, node_state in event.items():
                        if node_name == "agent":
                            msg = node_state["messages"][-1]
                            if not msg.tool_calls:
                                print(f" 助手: {msg.content}")
                            else:
                                print(f" 模型决定调用工具: {[tc['name'] for tc in msg.tool_calls]}")
                        elif node_name == "respond":
                            msg = node_state["messages"][-1]
                            print(f" 最终答复: {msg.content}")

            # print("\n" + "="*60)
            # print(" 开启全新会话 (session_002)，测试失去记忆...")

            #  # 换掉 thread_id
            # new_config = {"configurable": {"thread_id": "session_002"}}
            
            # # 直接单问 T001，看模型会怎么反应
            # inputs_new = {"messages": [HumanMessage(content="T001")]}
            
            # async for event in app.astream(inputs_new, config=new_config):
            #     for node_name, node_state in event.items():
            #         if node_name == "agent":
            #             msg = node_state["messages"][-1]
            #             if not msg.tool_calls:
            #                 print(f" 助手: {msg.content}")
            #             else:
            #                 print(f" 模型决定调用工具: {[tc['name'] for tc in msg.tool_calls]}")
            #         elif node_name == "respond":
            #                 msg = node_state["messages"][-1]
            #                 print(f" 最终答复: {msg.content}")

if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
    logger.setLevel(logging.INFO)
    asyncio.run(main())

