"""FastAPI 应用入口：装配服务、生命周期与路由。"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.rest import router as rest_router
from app.api.ws_observer import create_observer_router
from app.api.ws_robot import create_robot_router
from app.config import Settings
from app.core.connection import ConnectionManager
from app.core.orchestrator import Orchestrator
from app.core.sessions import SessionService
from app.core.tasks import TaskService
from app.db.database import Database
from app.profiles.manager import ProfileManager
from app.services.llm import create_llm
from app.services.memory import MemoryService
from app.services.tools import ToolRegistry
from app.services.vector import create_vector_store

logger = logging.getLogger(__name__)


@dataclass
class AppState:
    settings: Settings
    db: Database
    profiles: ProfileManager
    sessions: SessionService
    memory: MemoryService
    tools: ToolRegistry
    llm: Any
    connections: ConnectionManager
    tasks: TaskService
    orchestrator: Orchestrator
    background_tasks: set[asyncio.Task] = field(default_factory=set)


def _setup_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


async def _sweeper(state: AppState) -> None:
    while True:
        await asyncio.sleep(max(state.settings.sweep_interval, 0.1))
        try:
            await state.connections.check_heartbeats(state.settings.offline_timeout)
            await state.sessions.sweep_idle()
            await state.tasks.sweep()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("后台巡检失败")


def create_app(settings: Settings | None = None) -> FastAPI:
    _setup_logging()
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 触发内置 Agent 注册
        from app.agents import registered_types

        db = Database(settings.db_path)
        await db.connect()

        profiles = ProfileManager(settings.profiles_dir, registered_types())
        profiles.load_all()
        if settings.watch_profiles:
            profiles.start_watch()

        llm = create_llm(settings)
        vector = create_vector_store(settings, db)
        memory = MemoryService(db, vector, llm, settings)
        tools = ToolRegistry(settings)
        connections = ConnectionManager(db)
        sessions = SessionService(db, settings)
        tasks = TaskService(settings, db, connections)
        orchestrator = Orchestrator(
            settings, db, profiles, sessions, memory, tools, llm, tasks, connections
        )
        state = AppState(
            settings=settings,
            db=db,
            profiles=profiles,
            sessions=sessions,
            memory=memory,
            tools=tools,
            llm=llm,
            connections=connections,
            tasks=tasks,
            orchestrator=orchestrator,
        )
        app.state.ctx = state

        async def _offline_handler(conn) -> None:
            await tasks.on_offline(conn)

        connections.on_offline = _offline_handler

        loop = asyncio.get_running_loop()

        def _on_profile_change(robot_type, loaded, error) -> None:
            payload = {
                "robot_type": robot_type,
                "version": loaded.version if loaded else None,
                "error": error,
            }

            def _emit() -> None:
                asyncio.create_task(connections.broadcast("profile_change", payload))

            loop.call_soon_threadsafe(_emit)

        profiles.on_change = _on_profile_change

        sweeper = asyncio.create_task(_sweeper(state))
        logger.info(
            "服务启动: profiles=%s db=%s llm=%s vector=%s",
            settings.profiles_dir,
            settings.db_path,
            settings.llm_provider,
            getattr(vector, "backend", "unknown"),
        )
        try:
            yield
        finally:
            sweeper.cancel()
            try:
                await sweeper
            except asyncio.CancelledError:
                pass
            for task in list(state.background_tasks):
                task.cancel()
            await tools.close()
            await vector.close()
            await db.close()
            logger.info("服务已停止")

    app = FastAPI(title="机器人云端大脑", version=settings.server_version, lifespan=lifespan)
    app.state.ctx = None

    app.include_router(create_robot_router())
    app.include_router(create_observer_router())
    app.include_router(rest_router)

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "version": settings.server_version}

    @app.get("/simulator")
    async def simulator() -> Any:
        page: Path = settings.static_dir / "simulator.html"
        if not page.exists():
            return {"message": "模拟页未安装", "health": "/health"}
        return FileResponse(page)

    @app.get("/")
    async def index() -> Any:
        page: Path = settings.static_dir / "index.html"
        if not page.exists():
            return {"message": "调试页未安装", "health": "/health"}
        return FileResponse(page)

    return app


app = create_app()
