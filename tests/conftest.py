import asyncio
import os
import socket
import sys
from contextlib import asynccontextmanager, closing
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psycopg2
import pytest
import pytest_asyncio
import uvicorn
from dotenv import dotenv_values
from psycopg2 import sql
from psycopg2.extensions import make_dsn

sys.path.append(str(Path(__file__).resolve().parent.parent))

from service_desk.paths import ENV_FILE, PROJECT_ROOT


@pytest.fixture
def run_api(monkeypatch, tmp_path):
    from service_desk import api

    monkeypatch.setattr(api, "AGENT_CHECKPOINT_PATH", tmp_path / "agent_checkpoints.sqlite")

    @asynccontextmanager
    async def start():
        with socket.socket() as listener, monkeypatch.context() as env:
            listener.bind(("127.0.0.1", 0))
            host, port = listener.getsockname()
            base_url = f"http://{host}:{port}"
            env.setenv("NO_PROXY", "127.0.0.1,localhost")
            env.setenv("API_BASE_URL", base_url)
            server = uvicorn.Server(uvicorn.Config(api.app, log_config=None, access_log=False))
            task = asyncio.create_task(server.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(10):
                    while not server.started:
                        if task.done():
                            await task
                            raise RuntimeError("FastAPI 测试服务未能启动")
                        await asyncio.sleep(0.01)
                yield base_url
            finally:
                server.should_exit = True
                await asyncio.wait_for(task, timeout=10)

    return start


@pytest_asyncio.fixture
async def api_base_url(run_api):
    async with run_api() as base_url:
        yield base_url


def query(dsn, statement, params=()):
    with closing(psycopg2.connect(dsn)) as conn, conn, conn.cursor() as cursor:
        cursor.execute(statement, params)
        return cursor.fetchall() if cursor.description else None


@pytest.fixture
def repair_database(monkeypatch):
    base_url = os.getenv("TEST_DATABASE_URL") or dotenv_values(ENV_FILE).get("DATABASE_URL") or ""
    target = urlsplit(base_url)
    if target.hostname not in ("localhost", "127.0.0.1", "::1") or target.path != "/repair_system":
        pytest.fail("会话集成测试需要在 .env 中配置本机 repair_system 数据库")

    schema = sql.Identifier(f"test_session_{uuid4().hex}")
    dsn = make_dsn(base_url, options=f"-c search_path={schema.string}")
    query(base_url, sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        with closing(psycopg2.connect(dsn)) as conn, conn, conn.cursor() as cursor:
            for migration in sorted((PROJECT_ROOT / "sql").glob("*.sql")):
                cursor.execute(migration.read_text(encoding="utf-8-sig"))
        monkeypatch.setenv("DATABASE_URL", dsn)

        def query_repair(statement, params=()):
            return query(dsn, statement, params)

        yield query_repair
    finally:
        query(base_url, sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


@pytest.fixture
def account_password(repair_database):
    from service_desk.auth import password_hasher

    password = token_urlsafe(24)
    password_hash = password_hasher.hash(password)
    repair_database(
        """
        INSERT INTO users (user_id, username, password_hash)
        VALUES ('U001', 'U001', %s), ('U002', 'U002', %s)
        """,
        (password_hash, password_hash),
    )
    return password


@pytest_asyncio.fixture
async def login_token(api_base_url, account_password):
    async with httpx.AsyncClient(trust_env=False) as client:
        async def login(user_id="U001"):
            response = await client.post(
                f"{api_base_url}/auth/login",
                json={"username": user_id, "password": account_password},
            )
            assert response.status_code == 200
            session = response.json()
            assert session["user_id"] == user_id
            return session["token"]

        yield login
