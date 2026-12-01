"""REST / 管理接口（最小调试页使用）。"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.deps import admin_auth, ctx_of
from app.profiles.schema import ProfileError
from app.protocol.errors import ErrorCode
from app.utils import json_loads, now_ts

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(admin_auth)])


def _clamp(limit: int, offset: int) -> tuple[int, int]:
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    return limit, offset


async def _default_user(ctx) -> str | None:
    online = ctx.connections.online_connections()
    if online:
        return online[0].user_id
    row = await ctx.db.fetchone("SELECT user_id FROM users ORDER BY created_at ASC LIMIT 1")
    return row["user_id"] if row else None


@router.get("/sessions/{session_id}/messages")
async def session_messages(
    request: Request, session_id: str, limit: int = 200
) -> dict[str, Any]:
    """按时间正序返回某个会话的完整消息（含工具调用与机器人事件）。"""
    ctx = ctx_of(request)
    limit = max(1, min(int(limit), 500))
    rows = await ctx.db.fetchall(
        "SELECT message_id, role, content, source, agent, tool_name, tool_calls, "
        "tool_call_id, task_id, turn_id, plan_id, unit_seq, created_at "
        "FROM messages WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
        (session_id, limit),
    )
    rows.reverse()
    items: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["tool_calls"] = json_loads(row.get("tool_calls"), []) if row.get("tool_calls") else []
        items.append(item)
    return {"session_id": session_id, "items": items}


@router.get("/status")
async def status(request: Request) -> dict[str, Any]:
    ctx = ctx_of(request)
    tasks_total = await ctx.db.fetchone("SELECT COUNT(*) AS total FROM tasks")
    active_tasks = await ctx.db.fetchone(
        "SELECT COUNT(*) AS total FROM tasks WHERE status IN "
        "('created','dispatched','running','paused','interrupted')"
    )
    memories = await ctx.db.fetchone(
        "SELECT COUNT(*) AS total FROM long_term_memories WHERE status='active'"
    )
    return {
        "server_version": ctx.settings.server_version,
        "protocol_version": ctx.settings.protocol_version,
        "connections": ctx.connections.snapshot(),
        "profile_errors": ctx.profiles.errors,
        "counts": {
            "tasks": tasks_total["total"] if tasks_total else 0,
            "active_tasks": active_tasks["total"] if active_tasks else 0,
            "memories": memories["total"] if memories else 0,
        },
        "vector_backend": getattr(ctx.memory.vector, "backend", "unknown"),
        "llm_provider": ctx.settings.llm_provider,
        "llm_model": ctx.settings.llm_model,
    }


@router.get("/tasks")
async def list_tasks(
    request: Request,
    robot_id: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    ctx = ctx_of(request)
    limit, offset = _clamp(limit, offset)
    items = await ctx.tasks.list_tasks(robot_id=robot_id, limit=limit, offset=offset)
    return {"items": items, "limit": limit, "offset": offset}


@router.get("/tasks/{task_id}")
async def get_task(request: Request, task_id: str) -> dict[str, Any]:
    ctx = ctx_of(request)
    task = await ctx.tasks.task_public(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail={"code": ErrorCode.TASK_NOT_FOUND})
    return task


@router.get("/memories")
async def list_memories(
    request: Request,
    user_id: str | None = None,
    limit: int = 20,
    offset: int = 0,
    include_superseded: bool = False,
) -> dict[str, Any]:
    ctx = ctx_of(request)
    limit, offset = _clamp(limit, offset)
    user = user_id or await _default_user(ctx)
    if not user:
        return {"items": [], "limit": limit, "offset": offset}
    items = await ctx.memory.list_memories(
        user, limit=limit, offset=offset, include_superseded=include_superseded
    )
    total = await ctx.memory.count(user)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.delete("/memories/{memory_id}")
async def delete_memory(request: Request, memory_id: str, user_id: str | None = None) -> dict:
    ctx = ctx_of(request)
    user = user_id or await _default_user(ctx)
    if not user:
        raise HTTPException(status_code=400, detail="缺少 user_id")
    ok = await ctx.memory.delete(user, memory_id)
    if not ok:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"deleted": memory_id}


@router.delete("/memories")
async def clear_memories(
    request: Request, session_id: str | None = None, user_id: str | None = None
) -> dict:
    ctx = ctx_of(request)
    user = user_id or await _default_user(ctx)
    if not user:
        raise HTTPException(status_code=400, detail="缺少 user_id")
    if session_id:
        count = await ctx.memory.clear_by_session(user, session_id)
    else:
        count = await ctx.memory.clear_all(user)
    return {"deleted": count, "session_id": session_id}


@router.get("/admin/profiles")
async def list_profiles(request: Request, limit: int = 20, offset: int = 0) -> dict:
    ctx = ctx_of(request)
    limit, offset = _clamp(limit, offset)
    items = ctx.profiles.list_profiles()
    return {
        "items": items[offset : offset + limit],
        "total": len(items),
        "limit": limit,
        "offset": offset,
        "errors": ctx.profiles.errors,
    }


@router.post("/admin/profiles/{robot_type}/reload")
async def reload_profile(request: Request, robot_type: str) -> dict:
    ctx = ctx_of(request)
    try:
        loaded = ctx.profiles.reload(robot_type)
    except ProfileError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": ErrorCode.PROFILE_LOAD_FAILED, "message": str(exc)},
        ) from exc
    await ctx.connections.broadcast(
        "profile_change",
        {
            "robot_type": robot_type,
            "version": loaded.version,
            "action": "reload",
        },
    )
    return {
        "robot_type": robot_type,
        "version": loaded.version,
        "agents": [agent.name for agent in loaded.profile.enabled_agents()],
    }


@router.post("/admin/profiles/{robot_type}/rollback")
async def rollback_profile(request: Request, robot_type: str) -> dict:
    ctx = ctx_of(request)
    try:
        loaded = ctx.profiles.rollback(robot_type)
    except ProfileError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": ErrorCode.PROFILE_LOAD_FAILED, "message": str(exc)},
        ) from exc
    await ctx.connections.broadcast(
        "profile_change",
        {"robot_type": robot_type, "version": loaded.version, "action": "rollback"},
    )
    return {"robot_type": robot_type, "version": loaded.version}


@router.get("/admin/agents")
async def list_agents(
    request: Request, robot_id: str | None = None, limit: int = 20, offset: int = 0
) -> dict:
    ctx = ctx_of(request)
    limit, offset = _clamp(limit, offset)
    profiles: list[dict] = []
    loaded = None
    if robot_id:
        row = await ctx.db.fetchone("SELECT robot_type FROM robots WHERE robot_id=?", (robot_id,))
        if row:
            try:
                loaded, _ = ctx.profiles.get(row["robot_type"])
            except ProfileError:
                loaded = None
    if loaded is None:
        try:
            loaded, _ = ctx.profiles.get(None)
        except ProfileError:
            loaded = None
    if loaded is not None:
        for agent in loaded.profile.enabled_agents():
            profiles.append(
                {
                    "name": agent.name,
                    "type": agent.type,
                    "enabled": agent.enabled,
                    "description": agent.description,
                    "tools": agent.tools,
                    "capabilities": [
                        f"{domain.domain}.{intent.intent}"
                        for domain in agent.capabilities
                        for intent in domain.intents
                    ],
                }
            )
    runs = await ctx.db.fetchall(
        "SELECT * FROM agent_runs ORDER BY created_at DESC LIMIT 20"
    )
    return {
        "robot_type": loaded.robot_type if loaded else None,
        "version": loaded.version if loaded else None,
        "agents": profiles[offset : offset + limit],
        "total": len(profiles),
        "limit": limit,
        "offset": offset,
        "recent_runs": runs,
        "online": [
            {
                "robot_id": conn.robot_id,
                "recent_runs": list(conn.runtime.agent_recent)[:10],
            }
            for conn in ctx.connections.online_connections()
        ],
    }


@router.get("/admin/robots/{robot_id}")
async def get_robot(request: Request, robot_id: str) -> dict:
    ctx = ctx_of(request)
    row = await ctx.db.fetchone("SELECT * FROM robots WHERE robot_id=?", (robot_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="机器人不存在")
    conn = ctx.connections.get_any(robot_id)
    active = await ctx.tasks.active_task_info(robot_id) if conn else None
    health = conn.runtime.health if conn and conn.runtime.health else None
    if health is None:
        raw = row["health_json"] if "health_json" in row.keys() else None
        health = json_loads(raw, {}) if raw else None
    reported_at = row["health_reported_at"] if "health_reported_at" in row.keys() else None
    stale = bool(
        reported_at and now_ts() - float(reported_at) > ctx.settings.health_interval * 3
    )
    return {
        "robot": row,
        "online": bool(conn and conn.online),
        "session_id": conn.session_id if conn else None,
        "robot_state": conn.runtime.last_state if conn else None,
        "health": health,
        "health_reported_at": reported_at,
        "health_stale": stale,
        "active_task": active,
        "profile": {
            "robot_type": conn.robot_type if conn else row["robot_type"],
            "version": conn.profile_version if conn else row["profile_version"],
            "source": conn.profile_source if conn else row["profile_source"],
        },
    }


class DebugChatBody(BaseModel):
    query: str = Field(min_length=1)
    robot_id: str | None = None
    request_id: str | None = None


@router.post("/debug/chat")
async def debug_chat(request: Request, body: DebugChatBody) -> dict:
    ctx = ctx_of(request)
    conn = None
    if body.robot_id:
        conn = ctx.connections.get(body.robot_id)
    else:
        online = ctx.connections.online_connections()
        conn = online[0] if online else None
    if conn is None:
        raise HTTPException(
            status_code=409,
            detail={"code": ErrorCode.ROBOT_OFFLINE, "message": "机器人不在线，无法注入指令"},
        )
    task = asyncio.create_task(
        ctx.orchestrator.handle_query(conn, body.query, body.request_id)
    )
    ctx.background_tasks.add(task)
    task.add_done_callback(ctx.background_tasks.discard)
    return {
        "accepted": True,
        "robot_id": conn.robot_id,
        "session_id": conn.session_id,
        "query": body.query,
    }
