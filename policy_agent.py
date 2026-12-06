import os
import sys
import json
import asyncio
from mcp_policy_client import READ_ONLY_TOOL_NAMES
from policy_qa import get_llm
from mcp import StdioServerParameters, ClientSession
from mcp.client.stdio import stdio_client
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

async def main():
    # 启动 MCP 服务端子进程
    server_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_policy_server.py")
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
        env=None
    )

    print(" 启动 MCP 服务端...")
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 发现工具并转为 LangChain 格式
            print(" 获取工具列表并构建大模型可识别的格式...")
            tools_response = await session.list_tools()

            langchain_tools = []
            for tool in tools_response.tools:
                if tool.name not in READ_ONLY_TOOL_NAMES:
                    continue
                # 兼容 v1 的 inputSchema 和 v2 的 input_schema
                schema = getattr(tool, "input_schema", getattr(tool, "inputSchema", {}))

                # LangChain 的工具定义标准格式
                langchain_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description.strip() if tool.description else "",
                        "parameters": schema
                    }
                })
            
            # 获取大模型并绑定工具
            llm = get_llm()
            llm_with_tools = llm.bind_tools(langchain_tools)
            print(f" 模型已绑定 {len(langchain_tools)} 个工具。\n")

            # 多轮对话演练
            messages = []
            user_inputs = [
                "我的工单处理了吗？",   # 第一轮：故意不给工单号
                "T001"                 # 第二轮：只给工单号
            ]

            for turn, user_text in enumerate(user_inputs, 1):
                print("\n" + "="*60)
                print(f"第 {turn} 轮对话")
                print(f"用户: {user_text}")
                
                # 把用户输入加入历史
                messages.append(HumanMessage(content=user_text))

                ai_msg = await llm_with_tools.ainvoke(messages)

                messages.append(ai_msg) # 无论如何，AI 的回复都要进历史
                    
                if not ai_msg.tool_calls:
                    # 模型没有调用工具，直接输出文本回复，本轮结束
                    print(f" 助手: {ai_msg.content}")
                    continue

                # 模型要调用工具
                print(f" 模型决定调用工具: {[tc['name'] for tc in ai_msg.tool_calls]}")

                for tool_call in ai_msg.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_call_id = tool_call["id"]
                    if tool_name not in READ_ONLY_TOOL_NAMES:
                        messages.append(ToolMessage(content="当前模型工具流程只允许查询。", tool_call_id=tool_call_id))
                        continue
                    print(f"  -> 参数: {tool_args}")

                    # 执行工具
                    try:
                        result = await session.call_tool(tool_name, arguments=tool_args)

                        is_error = getattr(result, "is_error", getattr(result, "isError", False))

                        if is_error:
                            err_text = "\n".join([c.text for c in result.content if hasattr(c, "text")])
                            print(f"  工具执行失败: {err_text}")
                            messages.append(ToolMessage(content=json.dumps({"error": err_text}), tool_call_id=tool_call_id))
                        else:
                            structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
                            if structured and "result" in structured:
                                data = structured["result"]
                                print(f"  工具返回: {json.dumps(data, ensure_ascii=False)}")
                                messages.append(ToolMessage(content=json.dumps(data, ensure_ascii=False), tool_call_id=tool_call_id))
                            else:
                                    text_content = "".join([c.text for c in result.content if hasattr(c, "text")])
                                    messages.append(ToolMessage(content=text_content, tool_call_id=tool_call_id))
                    except Exception as e:
                            print(f"  异常: {e}")
                            messages.append(ToolMessage(content=json.dumps({"error": str(e)}), tool_call_id=tool_call_id))
                reply_instructions = SystemMessage(content=(
                    "根据工具返回的事实回答。政策问答保留支持结论的条款。"
                    "工单查询成功时，只说明工单编号和当前状态，pending 表示待处理，closed 表示已关闭。"
                    "工具执行失败时，说明查询失败和工具返回的原因。"
                ))
                final_response = await llm_with_tools.ainvoke(
                    [reply_instructions, *messages], tool_choice="none"
                )
                messages.append(final_response)
                print("\n 模型的最终答复:")
                print(final_response.content)



            # # 测试用例：让模型自己决定是否调用
            # test_questions = [
            #     "备用投影仪最多能借多久？",  # 预期：需要查政策
            #     "查一下工单 T001 的进度",   # 预期：选 get_ticket_status (传参 T001)
            #     "我的工单处理了吗？",       # 预期：由于缺少工单号，模型可能会拒绝调用工具，或者向你要工单号
            #     "帮我查一下 de7ce0c7-0673-411c-ba17-74d18c16cc5b 的进度" # 预期：选 get_ticket_status
            # ]

            # for question in test_questions:
            #     print("="*60)
            #     print(f" 用户提问: {question}")

            #     # 消息历史列表
            #     messages = [HumanMessage(content=question)]

            #     # 发送给模型
            #     ai_msg = await llm_with_tools.ainvoke(messages)

            #     # 检查模型是否决定调用工具
            #     if not ai_msg.tool_calls:
            #         print(" 模型直接回复 (未调用工具):")
            #         print(ai_msg.content)
            #         continue
                
            #     # 如果调用了工具，把模型这条消息也加入历史
            #     messages.append(ai_msg)
            #     print(f" 模型决定调用工具！(共 {len(ai_msg.tool_calls)} 个)")

            #     # 真正执行工具调用
            #     for tool_call in ai_msg.tool_calls:
            #         tool_name = tool_call["name"]
            #         tool_args = tool_call["args"]
            #         tool_call_id = tool_call["id"]

            #         print(f"  -> 准备调用: {tool_name}")
            #         print(f"  -> 参数: {tool_args}")
                    
            #         try:
            #             result = await session.call_tool(tool_name, arguments=tool_args)

            #             # 兼容 v1 的 isError 和 v2 的 is_error
            #             is_error = getattr(result, "is_error", getattr(result, "isError", False))

            #             if is_error:
            #                 error_content = "\n".join([c.text for c in result.content if hasattr(c, "text")])
            #                 print(f"  工具执行失败: {error_content}")
            #                 # 将错误作为工具结果交给模型
            #                 messages.append(ToolMessage(
            #                     content=json.dumps({"error": error_content}),
            #                     tool_call_id=tool_call_id
            #                     ))
            #             else:
            #                 print("  工具执行成功，返回结果:")
                        
            #                 # 尝试解析 Structured Output
            #                 structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
            #                 if structured and "result" in structured:
            #                     # 拿到业务字典
            #                     data = structured["result"]
            #                     serialized = json.dumps(data, ensure_ascii=False)
            #                     print(f"     {serialized}")
            #                     messages.append(ToolMessage(
            #                         content=serialized,
            #                         tool_call_id=tool_call_id
            #                     ))
            #                 else:
            #                     text_content = "".join([c.text for c in result.content if hasattr(c, "text")])
            #                     messages.append(ToolMessage(
            #                         content=text_content,
            #                         tool_call_id=tool_call_id
            #                     ))
            #         except Exception as e:
            #             print(f"  客户端调用异常: {e}")
            #             messages.append(ToolMessage(
            #                 content=json.dumps({"error": str(e)}),
            #                 tool_call_id=tool_call_id
            #             ))
            #     # 第二次请求模型：模型根据工具结果，生成最终的回复
            #     print("\n 工具执行完毕，将结果连同历史发给模型，等待最终回答...")
            #     reply_instructions = SystemMessage(content=(
            #         "根据工具返回的事实回答。政策问答保留支持结论的条款。"
            #         "工单查询成功时，只说明工单编号和当前状态，pending 表示待处理，closed 表示已关闭。"
            #         "工具执行失败时，说明查询失败和工具返回的原因。"
            #     ))
            #     final_response = await llm_with_tools.ainvoke(
            #         [reply_instructions, *messages], tool_choice="none"
            #     )

            #     print("\n 模型的最终答复:")
            #     print(final_response.content)

if __name__ == "__main__":
    asyncio.run(main())          

