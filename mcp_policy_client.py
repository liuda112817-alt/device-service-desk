import os
import sys
import json
import logging
import asyncio
from mcp import StdioServerParameters, ClientSession
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)
READ_ONLY_TOOL_NAMES = frozenset({"ask_policy", "get_ticket_status", "list_my_devices"})

async def main():
    # 设置服务端启动参数
    # sys.executable 保证使用的是当前运行代码的 Python 解释器
    server_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_policy_server.py")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
        env=None # 可以在这里传入环境变量
    )

    logger.info("正在启动 MCP 服务端进程...")

    # 启动子进程并建立 stdio 连接
    async with stdio_client(server_params) as (read_stream, write_stream):
        logger.info("连接已建立，正在初始化会话...")

        # 进入 ClientSession 会话
        async with ClientSession(read_stream, write_stream) as session:
            # 完成协议版本和能力协商
            await session.initialize()
            logger.info("会话初始化完成！\n")

            # 发现工具 (List Tools)
            logger.info("正在向服务端请求工具列表...")
            tools_response = await session.list_tools()

            for tool in tools_response.tools:
                print(f" 工具名称: {tool.name}")
                print(f" 工具描述: {tool.description.strip() if tool.description else '无'}")
                schema = getattr(tool, "input_schema", getattr(tool, "inputSchema", {}))
                print(f" 参数结构: {json.dumps(schema, ensure_ascii=False)}")

                required_params = schema.get("required", [])
                if "question" in required_params:
                    print(" 确认：'question' 是必填项 (required)")
                else:
                    print(" 警告：'question' 不是必填项")
            print("\n")

            # 调用工具 (Call Tool)
            question = "同一台设备已有待处理工单，又出现故障，该怎么办？"
            logger.info(f" 正在调用工具 ask_policy，提问: {question}")

            try:
                result = await session.call_tool(
                    "ask_policy", 
                    arguments={"question": question}
                )

                # 检查是否发生错误 (is_error / isError)
                # 兼容 v1 的 isError 和 v2 的 is_error
                is_error = getattr(result, "is_error", getattr(result, "isError", False))

                if is_error:
                    print("\n 工具调用失败 (Tool Error)!")
                    print("错误详情:")
                    for content in result.content:
                        if hasattr(content, "text"):
                            print(content.text)
                    return

                print("\n 工具调用成功！")
                
                # 读取结构化输出 (Structured Output)
                # 兼容 v1 的 structuredContent 和 v2 的 structured_content
                structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
                if structured and "result" in structured:
                        data = structured["result"]
                        print(f"\n 回答:\n{data.get('answer')}")
                        print(f"\n 引用来源 (Sources):")
                        sources = data.get("sources", [])
                        if not sources:
                            print("  (无)")
                        for src in sources:
                            print(f"  [{src.get('id')}] {src.get('source')} | {src.get('section')}")
                else:
                    # 如果没有 structured_content，则退回到纯文本内容
                    print("\n 回答 (纯文本):")
                    for content in result.content:
                        if hasattr(content, "text"):
                            print(content.text)
            except Exception as e:
                print(f"\n 请求过程中发生异常: {e}")

if __name__ == "__main__":
    asyncio.run(main())
