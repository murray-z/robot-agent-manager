"""调试页 observer WebSocket。"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


def create_observer_router() -> APIRouter:
    router = APIRouter()

    @router.websocket("/ws/observer")
    async def observer_socket(websocket: WebSocket) -> None:
        ctx = websocket.app.state.ctx
        token = websocket.query_params.get("token") or websocket.headers.get("x-admin-token")
        if token != ctx.settings.admin_token:
            await websocket.close(code=4401)
            return
        await websocket.accept()
        ctx.connections.add_observer(websocket)
        try:
            await websocket.send_text(
                json.dumps(
                    {
                        "event": "snapshot",
                        "ts": 0,
                        "data": {
                            "connections": ctx.connections.snapshot(),
                            "profiles": ctx.profiles.list_profiles(),
                        },
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=30)
                except asyncio.TimeoutError:
                    await websocket.send_text(json.dumps({"event": "ping", "ts": 0, "data": {}}))
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.debug("observer 连接异常", exc_info=True)
        finally:
            ctx.connections.remove_observer(websocket)

    return router
