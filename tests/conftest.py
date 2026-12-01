"""pytest 公共夹具：每个用例独立启动一个服务实例。"""
from __future__ import annotations

import asyncio
import shutil
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
import uvicorn

from app.config import Settings
from app.main import create_app
from tests.helpers import FakeRobot, RestClient

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest_asyncio.fixture
async def server(tmp_path: Path):
    profiles_dir = tmp_path / "profiles"
    shutil.copytree(ROOT / "config" / "profiles", profiles_dir)
    port = free_port()
    settings = Settings(
        host="127.0.0.1",
        port=port,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "app.db",
        chroma_dir=tmp_path / "data" / "chroma",
        profiles_dir=profiles_dir,
        static_dir=ROOT / "app" / "static",
        robot_token="test-robot",
        admin_token="test-admin",
        llm_provider="fake",
        tools_mode="fake",
        vector_backend="sqlite",
        task_ack_timeout=0.3,
        task_ack_retries=3,
        control_ack_timeout=0.2,
        control_ack_retries=2,
        agent_timeout=5.0,
        heartbeat_interval=1.0,
        offline_timeout=1.5,
        sweep_interval=0.2,
        pending_ttl=120.0,
        pending_turns=3,
        memory_summary_every=3,
        watch_profiles=False,
    )
    settings.prepare_dirs()
    app = create_app(settings)
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", lifespan="on", ws_ping_interval=None
    )
    uvicorn_server = uvicorn.Server(config)
    task = asyncio.create_task(uvicorn_server.serve())
    for _ in range(200):
        if uvicorn_server.started:
            break
        await asyncio.sleep(0.02)
    if not uvicorn_server.started:
        task.cancel()
        raise RuntimeError("服务启动失败")

    rest = RestClient(f"http://127.0.0.1:{port}", "test-admin")
    handle = SimpleNamespace(
        settings=settings,
        app=app,
        port=port,
        rest=rest,
        base_url=f"http://127.0.0.1:{port}",
        ws_url=f"ws://127.0.0.1:{port}/ws/robot",
        profiles_dir=profiles_dir,
        state=app.state.ctx,
    )
    try:
        yield handle
    finally:
        await rest.close()
        uvicorn_server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=10)
        except asyncio.TimeoutError:
            task.cancel()


@pytest_asyncio.fixture
async def robot_factory(server):
    created: list[FakeRobot] = []

    async def _make(**kwargs) -> FakeRobot:
        kwargs.setdefault("url", server.ws_url)
        kwargs.setdefault("token", "test-robot")
        robot = FakeRobot(**kwargs)
        await robot.connect()
        created.append(robot)
        return robot

    yield _make
    for robot in created:
        try:
            await robot.close()
        except Exception:
            pass


@pytest_asyncio.fixture
async def robot(robot_factory):
    return await robot_factory()
