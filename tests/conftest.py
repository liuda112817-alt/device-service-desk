import asyncio
import socket
import sys
from pathlib import Path

import pytest_asyncio
import uvicorn

sys.path.append(str(Path(__file__).resolve().parent.parent))


@pytest_asyncio.fixture
async def api_base_url():
    from api import app

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("FastAPI 测试服务未能启动")
                    await asyncio.sleep(0.01)
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=10)
