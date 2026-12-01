"""会话管理。"""
from __future__ import annotations

import json
import logging

from app.config import Settings
from app.core.connection import RobotConnection
from app.db.database import Database
from app.utils import new_id, now_ts

logger = logging.getLogger(__name__)


def normalize_history(items: list[dict]) -> list[dict]:
    """合并相邻纯文本 assistant，并丢弃开头没有对应 user 的记录。"""
    merged: list[dict] = []
    for item in items:
        if (
            item["role"] == "assistant"
            and not item.get("tool_calls")
            and merged
            and merged[-1]["role"] == "assistant"
            and not merged[-1].get("tool_calls")
        ):
            merged[-1] = {
                **merged[-1],
                "content": f"{merged[-1].get('content') or ''}\n{item.get('content') or ''}".strip(),
            }
            continue
        merged.append(dict(item))
    while merged and merged[0]["role"] != "user":
        merged.pop(0)
    return merged


class SessionService:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.settings = settings

    async def get(self, session_id: str) -> dict | None:
        return await self.db.fetchone("SELECT * FROM sessions WHERE session_id=?", (session_id,))

    async def ensure_session(self, conn: RobotConnection) -> tuple[dict, bool]:
        """返回 (session, 是否新建)。会话空闲超时则结束并新建。"""
        now = now_ts()
        if conn.session_id:
            row = await self.get(conn.session_id)
            if row and row["status"] == "active" and now - float(row["last_active_at"]) <= self.settings.session_idle:
                await self.db.execute(
                    "UPDATE sessions SET last_active_at=? WHERE session_id=?",
                    (now, row["session_id"]),
                )
                row["last_active_at"] = now
                return row, False
            if row and row["status"] == "active":
                await self.end(row["session_id"], reason="idle_timeout")
        return await self.create(conn), True

    async def create(self, conn: RobotConnection) -> dict:
        session_id = new_id("sess")
        timestamp = now_ts()
        row = {
            "session_id": session_id,
            "user_id": conn.user_id,
            "robot_id": conn.robot_id,
            "status": "active",
            "started_at": timestamp,
            "last_active_at": timestamp,
        }
        await self.db.insert("sessions", row)
        conn.session_id = session_id
        conn.runtime.pending = None
        logger.info("机器人 %s 创建新会话 %s", conn.robot_id, session_id)
        await self.db.execute(
            "UPDATE robots SET status='online', last_seen_at=? WHERE robot_id=?",
            (timestamp, conn.robot_id),
        )
        return row

    async def history(self, session_id: str, turns: int) -> list[dict]:
        limit = max(turns, 1) * 4
        rows = await self.db.fetchall(
            "SELECT role, content, source, tool_calls, tool_call_id, tool_name FROM messages "
            "WHERE session_id=? AND role IN ('user','assistant','tool') "
            "AND (COALESCE(content,'') != '' OR tool_calls IS NOT NULL) "
            "ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        )
        items: list[dict] = []
        for row in reversed(rows):
            item: dict = {
                "role": row["role"],
                "content": row["content"] or "",
                "source": row.get("source") or "chat",
            }
            if row.get("tool_calls"):
                try:
                    item["tool_calls"] = json.loads(row["tool_calls"])
                except (TypeError, ValueError):
                    item["tool_calls"] = []
            if row.get("tool_call_id"):
                item["tool_call_id"] = row["tool_call_id"]
            if row.get("tool_name"):
                item["tool_name"] = row["tool_name"]
            items.append(item)
        return normalize_history(items)

    async def touch(self, session_id: str) -> None:
        await self.db.execute(
            "UPDATE sessions SET last_active_at=? WHERE session_id=?", (now_ts(), session_id)
        )

    async def end(self, session_id: str, reason: str = "manual") -> None:
        await self.db.execute(
            "UPDATE sessions SET status='ended', ended_at=?, last_active_at=? WHERE session_id=?",
            (now_ts(), now_ts(), session_id),
        )
        logger.info("会话 %s 结束（%s）", session_id, reason)

    async def sweep_idle(self) -> list[str]:
        rows = await self.db.fetchall(
            "SELECT session_id, last_active_at FROM sessions WHERE status='active'"
        )
        ended: list[str] = []
        now = now_ts()
        for row in rows:
            if now - float(row["last_active_at"]) > self.settings.session_idle:
                await self.end(row["session_id"], reason="idle_timeout")
                ended.append(row["session_id"])
        return ended
