"""SQLite 数据访问层（aiosqlite，单连接 + 全局写锁）。"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Iterable, Sequence

import aiosqlite

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    name TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS robots (
    robot_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    robot_type TEXT,
    profile_version TEXT,
    profile_source TEXT,
    status TEXT DEFAULT 'offline',
    last_seen_at REAL,
    health_json TEXT,
    health_reported_at REAL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    robot_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    started_at REAL NOT NULL,
    last_active_at REAL NOT NULL,
    ended_at REAL
);

CREATE TABLE IF NOT EXISTS response_plans (
    plan_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    unit_count INTEGER DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    created_at REAL NOT NULL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_id TEXT,
    plan_id TEXT,
    unit_seq INTEGER,
    agent TEXT,
    role TEXT NOT NULL,
    content TEXT,
    task_id TEXT,
    sources TEXT,
    source TEXT DEFAULT 'chat',
    tool_calls TEXT,
    tool_call_id TEXT,
    tool_name TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS long_term_memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    type TEXT NOT NULL,
    key TEXT,
    value TEXT,
    content TEXT NOT NULL,
    confidence REAL DEFAULT 0.5,
    weight REAL DEFAULT 0.5,
    source_session_id TEXT,
    source_message_ids TEXT,
    superseded_by TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_user ON long_term_memories(user_id, status);

CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    embedding TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vectors_user ON memory_vectors(user_id);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    turn_id TEXT,
    plan_id TEXT,
    unit_seq INTEGER,
    agent TEXT,
    session_id TEXT,
    robot_id TEXT NOT NULL,
    robot_type TEXT,
    profile_version TEXT,
    profile_source TEXT,
    mode TEXT NOT NULL DEFAULT 'serial',
    status TEXT NOT NULL,
    ack_at REAL,
    error TEXT,
    draft TEXT,
    paused_at REAL,
    interrupted_at REAL,
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_tasks_robot ON tasks(robot_id, status);

CREATE TABLE IF NOT EXISTS task_steps (
    step_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    domain TEXT NOT NULL,
    intent TEXT NOT NULL,
    resource TEXT,
    slots TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    progress REAL DEFAULT 0,
    timeout_ms INTEGER,
    error TEXT,
    report_seq INTEGER DEFAULT 0,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_steps_task ON task_steps(task_id, seq);

CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    trace_id TEXT,
    session_id TEXT,
    plan_id TEXT,
    unit_seq INTEGER,
    agent TEXT,
    input_digest TEXT,
    output_kind TEXT,
    latency_ms INTEGER,
    status TEXT,
    error TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_created ON agent_runs(created_at);

CREATE TABLE IF NOT EXISTS user_stats (
    user_id TEXT PRIMARY KEY,
    turn_count INTEGER NOT NULL DEFAULT 0,
    last_summary_turn INTEGER NOT NULL DEFAULT 0,
    last_summary_at REAL,
    updated_at REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA busy_timeout=5000")
        await self._conn.execute("PRAGMA foreign_keys=ON")
        await self._conn.executescript(SCHEMA)
        await self._ensure_columns()
        await self._conn.commit()

    async def _ensure_columns(self) -> None:
        """为已存在的旧库补齐新增列（轻量迁移）。"""
        cursor = await self._conn.execute("PRAGMA table_info(robots)")
        columns = {row[1] for row in await cursor.fetchall()}
        for name, ddl in (("health_json", "TEXT"), ("health_reported_at", "REAL")):
            if name not in columns:
                await self._conn.execute(f"ALTER TABLE robots ADD COLUMN {name} {ddl}")

        cursor = await self._conn.execute("PRAGMA table_info(messages)")
        columns = {row[1] for row in await cursor.fetchall()}
        for name, ddl in (
            ("source", "TEXT DEFAULT 'chat'"),
            ("tool_calls", "TEXT"),
            ("tool_call_id", "TEXT"),
            ("tool_name", "TEXT"),
        ):
            if name not in columns:
                await self._conn.execute(f"ALTER TABLE messages ADD COLUMN {name} {ddl}")

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("数据库尚未连接")
        return self._conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        async with self._lock:
            await self.conn.execute(sql, params)
            await self.conn.commit()

    async def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        async with self._lock:
            await self.conn.executemany(sql, rows)
            await self.conn.commit()

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        async with self._lock:
            cursor = await self.conn.execute(sql, params)
            row = await cursor.fetchone()
            await cursor.close()
        return dict(row) if row else None

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        async with self._lock:
            cursor = await self.conn.execute(sql, params)
            rows = await cursor.fetchall()
            await cursor.close()
        return [dict(row) for row in rows]

    async def insert(self, table: str, data: dict[str, Any]) -> None:
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["?"] * len(data))
        await self.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(data.values())
        )

    async def update(self, table: str, data: dict[str, Any], where: str, params: Sequence[Any]) -> None:
        assignments = ", ".join(f"{key} = ?" for key in data)
        await self.execute(
            f"UPDATE {table} SET {assignments} WHERE {where}", tuple(data.values()) + tuple(params)
        )
