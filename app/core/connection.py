"""连接管理：机器人连接、运行时状态与 observer 广播。"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from app.db.database import Database
from app.profiles.manager import LoadedProfile
from app.protocol.envelope import build_envelope
from app.protocol.errors import ErrorCode
from app.utils import now_ts

logger = logging.getLogger(__name__)

TERMINAL_TASK_STATUS = {"success", "failed", "cancelled", "timeout"}


@dataclass
class RobotRuntime:
    """单机器人的瞬态运行时（重启后可从数据库恢复任务，但瞬态事件不保留）。"""

    robot_id: str
    active_task_id: str | None = None
    task_events: dict[str, asyncio.Event] = field(default_factory=dict)
    ack_events: dict[str, asyncio.Event] = field(default_factory=dict)
    ack_results: dict[str, dict] = field(default_factory=dict)
    pending: dict | None = None
    last_state: dict = field(default_factory=dict)
    health: dict = field(default_factory=dict)
    health_alerts: set[str] = field(default_factory=set)
    last_msg_id: str | None = None
    turn_seq: int = 0
    agent_recent: deque = field(default_factory=lambda: deque(maxlen=20))
    active_stream: dict | None = None
    current_plan: dict | None = None
    monitored_steps: set[str] = field(default_factory=set)
    dispatch_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    output_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    seen_msg_ids: dict[str, float] = field(default_factory=dict)

    def is_duplicate(self, msg_id: str, window: float = 300.0) -> bool:
        now = now_ts()
        expired = [key for key, ts in self.seen_msg_ids.items() if now - ts > window]
        for key in expired:
            del self.seen_msg_ids[key]
        if msg_id in self.seen_msg_ids:
            return True
        self.seen_msg_ids[msg_id] = now
        return False

    def next_turn_id(self) -> str:
        self.turn_seq += 1
        return f"t_{int(now_ts() * 1000)}_{self.turn_seq:02d}"

    def task_event(self, task_id: str) -> asyncio.Event:
        event = self.task_events.get(task_id)
        if event is None:
            event = asyncio.Event()
            self.task_events[task_id] = event
        return event

    def ack_event(self, key: str) -> asyncio.Event:
        event = self.ack_events.get(key)
        if event is None:
            event = asyncio.Event()
            self.ack_events[key] = event
        return event

    def prepare_ack(self, key: str) -> asyncio.Event:
        self.ack_results.pop(key, None)
        event = asyncio.Event()
        self.ack_events[key] = event
        return event

    def set_ack(self, key: str, result: dict) -> None:
        self.ack_results[key] = result
        self.ack_event(key).set()

    def take_ack(self, key: str) -> dict | None:
        return self.ack_results.pop(key, None)

    def push_agent_run(self, record: dict) -> None:
        self.agent_recent.appendleft(record)


class RobotConnection:
    def __init__(
        self,
        robot_id: str,
        user_id: str,
        robot_type: str,
        websocket: Any,
        loaded: LoadedProfile,
        profile_source: str,
    ):
        self.robot_id = robot_id
        self.user_id = user_id
        self.robot_type = robot_type
        self.websocket = websocket
        self.loaded = loaded
        self.profile = loaded.profile
        self.profile_source = profile_source
        self.session_id: str | None = None
        self.connected_at = now_ts()
        self.last_seen = now_ts()
        self.online = True
        self.send_lock = asyncio.Lock()
        self.runtime = RobotRuntime(robot_id=robot_id)

    @property
    def profile_version(self) -> str:
        return self.loaded.version

    async def send(self, payload: dict) -> bool:
        if not self.online:
            return False
        async with self.send_lock:
            try:
                await self.websocket.send_text(json.dumps(payload, ensure_ascii=False))
                return True
            except Exception as exc:
                logger.warning("发送失败 robot=%s: %s", self.robot_id, exc)
                self.online = False
                return False

    async def send_error(
        self, code: str, message: str, ref_msg_id: str | None = None
    ) -> bool:
        data: dict[str, Any] = {"code": code, "message": message}
        if ref_msg_id:
            data["ref_msg_id"] = ref_msg_id
        return await self.send(build_envelope("system", "error", data))

    def touch(self) -> None:
        self.last_seen = now_ts()


class ConnectionManager:
    def __init__(self, db: Database):
        self.db = db
        self.robots: dict[str, RobotConnection] = {}
        self.observers: set[Any] = set()
        self.offline_pending: dict[str, RobotConnection] = {}
        self.on_offline = None  # type: ignore[assignment]
        self._lock = asyncio.Lock()

    async def register(self, conn: RobotConnection) -> RobotConnection | None:
        async with self._lock:
            previous = self.robots.get(conn.robot_id)
            self.robots[conn.robot_id] = conn
            self.offline_pending.pop(conn.robot_id, None)
        if previous is not None and previous is not conn:
            await previous.send_error(
                ErrorCode.CONN_REPLACED, "同一 robot_id 建立了新连接，旧连接已关闭"
            )
            previous.online = False
            try:
                await previous.websocket.close(code=4001)
            except Exception:
                pass
            logger.info("机器人 %s 旧连接被替换", conn.robot_id)
        return previous

    async def unregister(self, conn: RobotConnection) -> None:
        async with self._lock:
            if self.robots.get(conn.robot_id) is conn:
                del self.robots[conn.robot_id]
                conn.online = False
                # 保留待判定条目，连接断开超过离线阈值后再标记任务中断
                self.offline_pending[conn.robot_id] = conn
        conn.online = False
        await self.db.execute(
            "UPDATE robots SET status='offline', last_seen_at=? WHERE robot_id=?",
            (now_ts(), conn.robot_id),
        )

    def get(self, robot_id: str) -> RobotConnection | None:
        conn = self.robots.get(robot_id)
        if conn is not None and not conn.online:
            return None
        return conn

    def get_any(self, robot_id: str) -> RobotConnection | None:
        return self.robots.get(robot_id)

    def online_connections(self) -> list[RobotConnection]:
        return [conn for conn in self.robots.values() if conn.online]

    def add_observer(self, websocket: Any) -> None:
        self.observers.add(websocket)

    def remove_observer(self, websocket: Any) -> None:
        self.observers.discard(websocket)

    async def broadcast(self, event: str, data: dict) -> None:
        payload = {"event": event, "ts": int(now_ts() * 1000), "data": data}
        dead: list[Any] = []
        for websocket in list(self.observers):
            try:
                await websocket.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                dead.append(websocket)
        for websocket in dead:
            self.remove_observer(websocket)

    async def check_heartbeats(self, timeout: float) -> list[str]:
        """检测心跳超时的连接，返回被判定离线的 robot_id 列表。"""
        offline: list[str] = []
        now = now_ts()
        candidates: list[RobotConnection] = []
        for conn in list(self.robots.values()):
            if not conn.online:
                continue
            if now - conn.last_seen > timeout:
                candidates.append(conn)
        async with self._lock:
            for robot_id, conn in list(self.offline_pending.items()):
                if now - conn.last_seen > timeout:
                    del self.offline_pending[robot_id]
                    candidates.append(conn)
        for conn in candidates:
            conn.online = False
            offline.append(conn.robot_id)
            logger.warning("机器人 %s 心跳超时（%.0fs），判定离线", conn.robot_id, now - conn.last_seen)
            await self.db.execute(
                "UPDATE robots SET status='offline', last_seen_at=? WHERE robot_id=?",
                (now, conn.robot_id),
            )
            try:
                await conn.websocket.close(code=4002)
            except Exception:
                pass
            async with self._lock:
                if self.robots.get(conn.robot_id) is conn:
                    del self.robots[conn.robot_id]
            await self.broadcast(
                "robot_offline", {"robot_id": conn.robot_id, "reason": "heartbeat_timeout"}
            )
            if self.on_offline is not None:
                try:
                    await self.on_offline(conn)
                except Exception:
                    logger.exception("离线处理失败")
        return offline

    def snapshot(self) -> dict:
        return {
            "online": [
                {
                    "robot_id": conn.robot_id,
                    "user_id": conn.user_id,
                    "robot_type": conn.robot_type,
                    "profile_version": conn.profile_version,
                    "profile_source": conn.profile_source,
                    "session_id": conn.session_id,
                    "connected_at": conn.connected_at,
                    "last_seen": conn.last_seen,
                    "active_task_id": conn.runtime.active_task_id,
                    "robot_state": conn.runtime.last_state,
                    "health": conn.runtime.health or None,
                }
                for conn in self.robots.values()
                if conn.online
            ],
            "observer_count": len(self.observers),
        }
