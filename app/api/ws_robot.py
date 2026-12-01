"""机器人 WSS 接入：hello 鉴权、心跳、消息分发。"""
from __future__ import annotations

import asyncio
import json
import logging
import re

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.connection import RobotConnection
from app.profiles.schema import ROBOT_TYPE_RE, ProfileError
from app.protocol.envelope import (
    ChatData,
    HelloData,
    build_envelope,
    parse_data,
    parse_envelope,
)
from app.protocol.errors import ErrorCode, ProtocolError
from app.utils import json_dumps, now_ms, now_ts

logger = logging.getLogger(__name__)


def create_robot_router() -> APIRouter:
    router = APIRouter()
    background_tasks: set[asyncio.Task] = set()

    @router.websocket("/ws/robot")
    async def robot_socket(websocket: WebSocket) -> None:
        await websocket.accept()
        ctx = websocket.app.state.ctx
        conn: RobotConnection | None = None
        try:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            except asyncio.TimeoutError:
                await websocket.close(code=4003)
                return
            try:
                envelope = parse_envelope(json.loads(raw))
                if envelope.type != "hello":
                    raise ProtocolError(ErrorCode.PROTOCOL_INVALID, "建连后首帧必须是 hello")
                hello: HelloData = parse_data(envelope)
                conn = await _authenticate(ctx, websocket, hello, envelope.msg_id)
            except ProtocolError as exc:
                await websocket.send_text(
                    json.dumps(
                        build_envelope(
                            "system",
                            "error",
                            {"code": exc.code, "message": exc.message},
                        ),
                        ensure_ascii=False,
                    )
                )
                await websocket.close(code=4003)
                return
            except ProfileError as exc:
                await websocket.send_text(
                    json.dumps(
                        build_envelope(
                            "system",
                            "error",
                            {"code": ErrorCode.PROFILE_LOAD_FAILED, "message": str(exc)},
                        ),
                        ensure_ascii=False,
                    )
                )
                await websocket.close(code=4003)
                return

            await ctx.connections.register(conn)
            session, created = await ctx.sessions.ensure_session(conn)
            await _send_hello_ack(conn, session["session_id"])
            await ctx.connections.broadcast(
                "robot_online",
                {
                    "robot_id": conn.robot_id,
                    "user_id": conn.user_id,
                    "robot_type": conn.robot_type,
                    "profile_version": conn.profile_version,
                    "profile_source": conn.profile_source,
                    "session_id": session["session_id"],
                },
            )
            if created:
                await ctx.orchestrator.send_greeting(conn, session)
            else:
                await ctx.orchestrator.handle_reconnect(conn)
            await _send_state_sync(conn)
            while True:
                raw = await websocket.receive_text()
                conn.touch()
                try:
                    await _dispatch_message(ctx, conn, raw, background_tasks)
                except ProtocolError as exc:
                    await conn.send_error(exc.code, exc.message, exc.ref_msg_id)
                except Exception:
                    logger.exception("处理上行消息失败")
                    await conn.send_error(ErrorCode.INTERNAL_ERROR, "服务内部错误")
        except WebSocketDisconnect:
            logger.info("机器人连接断开: %s", conn.robot_id if conn else "unknown")
        except Exception:
            logger.exception("机器人连接异常")
        finally:
            if conn is not None:
                await ctx.connections.unregister(conn)

    return router


async def _authenticate(
    ctx, websocket: WebSocket, hello: HelloData, msg_id: str
) -> RobotConnection:
    settings = ctx.settings
    if hello.token != settings.robot_token:
        raise ProtocolError(ErrorCode.AUTH_FAILED, "设备密钥错误")
    robot_type = (hello.robot_type or "").strip()
    if not robot_type:
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, "hello 缺少 robot_type")
    if not ROBOT_TYPE_RE.match(robot_type):
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, f"robot_type 不合法: {robot_type}")
    if not hello.robot_id or not hello.user_id:
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, "hello 缺少 robot_id / user_id")

    robot = await ctx.db.fetchone("SELECT * FROM robots WHERE robot_id=?", (hello.robot_id,))
    if robot is not None and robot["user_id"] != hello.user_id:
        raise ProtocolError(ErrorCode.AUTH_FAILED, "user_id 与已绑定机器人不一致")

    loaded, source = ctx.profiles.get(robot_type)

    timestamp = now_ts()
    if await ctx.db.fetchone("SELECT user_id FROM users WHERE user_id=?", (hello.user_id,)) is None:
        await ctx.db.insert("users", {"user_id": hello.user_id, "name": "", "created_at": timestamp})
    if robot is None:
        await ctx.db.insert(
            "robots",
            {
                "robot_id": hello.robot_id,
                "user_id": hello.user_id,
                "robot_type": robot_type,
                "profile_version": loaded.version,
                "profile_source": source,
                "status": "online",
                "last_seen_at": timestamp,
                "created_at": timestamp,
            },
        )
    else:
        await ctx.db.update(
            "robots",
            {
                "robot_type": robot_type,
                "profile_version": loaded.version,
                "profile_source": source,
                "status": "online",
                "last_seen_at": timestamp,
            },
            "robot_id=?",
            (hello.robot_id,),
        )

    if source == "fallback":
        logger.warning(
            "机器人 %s 上报未注册的 robot_type=%s，已回退 default.yaml",
            hello.robot_id,
            robot_type,
        )

    conn = RobotConnection(
        robot_id=hello.robot_id,
        user_id=hello.user_id,
        robot_type=robot_type,
        websocket=websocket,
        loaded=loaded,
        profile_source=source,
    )
    # 复用已有连接上的会话/待补全状态
    previous = ctx.connections.get_any(hello.robot_id)
    if previous is not None:
        conn.session_id = previous.session_id
        conn.runtime.pending = previous.runtime.pending
        conn.runtime.last_state = previous.runtime.last_state
        conn.runtime.health = previous.runtime.health
        conn.runtime.health_alerts = set(previous.runtime.health_alerts)
        conn.runtime.last_msg_id = previous.runtime.last_msg_id
    logger.info(
        "机器人 %s 连接成功 user=%s type=%s profile=%s(%s)",
        hello.robot_id,
        hello.user_id,
        robot_type,
        loaded.version,
        source,
    )
    return conn


async def _send_hello_ack(conn: RobotConnection, session_id: str) -> None:
    ctx = conn.websocket.app.state.ctx
    await conn.send(
        build_envelope(
            "system",
            "hello_ack",
            {
                "session_id": session_id,
                "server_version": ctx.settings.server_version,
                "robot_type": conn.profile.robot_type,
                "profile_version": conn.profile_version,
                "profile_source": conn.profile_source,
            },
        )
    )


async def _send_state_sync(conn: RobotConnection, last_msg_id: str | None = None) -> None:
    ctx = conn.websocket.app.state.ctx
    data = await ctx.tasks.state_sync_payload(conn, last_msg_id)
    await conn.send(build_envelope("state", "state_sync", data))


async def _dispatch_message(ctx, conn: RobotConnection, raw: str, background: set) -> None:
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, "消息不是合法 JSON") from exc
    envelope = parse_envelope(payload)
    if conn.runtime.is_duplicate(envelope.msg_id):
        logger.info("忽略重复消息 %s", envelope.msg_id)
        return
    data = parse_data(envelope)

    if envelope.type == "heartbeat":
        conn.touch()
        await conn.send(
            build_envelope("system", "heartbeat_ack", {"ts": now_ms()})
        )
        return

    if envelope.type == "hello":
        await _handle_rehello(ctx, conn, data)
        return

    if envelope.type == "chat":
        chat: ChatData = data
        if chat.session_id and conn.session_id and chat.session_id != conn.session_id:
            raise ProtocolError(
                ErrorCode.SESSION_MISMATCH,
                "上行 session_id 与云端当前会话不一致",
                ref_msg_id=envelope.msg_id,
            )
        task = asyncio.create_task(
            ctx.orchestrator.handle_query(conn, chat.query, chat.request_id)
        )
        background.add(task)
        task.add_done_callback(background.discard)
        return

    if envelope.type == "task_ack":
        await ctx.tasks.handle_ack(conn.robot_id, data)
        return

    if envelope.type == "task_status":
        await ctx.tasks.handle_status(conn.robot_id, data)
        return

    if envelope.type == "task_control_ack":
        await ctx.tasks.handle_control_ack(conn.robot_id, data)
        return

    if envelope.type == "robot_state":
        conn.runtime.last_state = {
            "pose": data.pose,
            "battery": data.battery,
            "state": data.state,
        }
        await ctx.connections.broadcast(
            "robot_state", {"robot_id": conn.robot_id, **conn.runtime.last_state}
        )
        return

    if envelope.type == "robot_health":
        await _handle_health(ctx, conn, data)
        return

    if envelope.type == "sync_request":
        conn.runtime.last_msg_id = envelope.msg_id
        await _send_state_sync(conn, data.last_msg_id)
        return

    raise ProtocolError(ErrorCode.PROTOCOL_INVALID, f"未支持的上行消息 {envelope.type}")


async def _handle_health(ctx, conn: RobotConnection, data) -> None:
    """保存本体资源快照，按阈值触发一次主动播报。"""
    reported_at = data.reported_at or now_ms()
    snapshot = {
        "reported_at": reported_at,
        "battery": data.battery.model_dump(),
        "health": data.health,
        "components": [item.model_dump() for item in data.components],
        "resources": data.resources,
        "errors": [item.model_dump() for item in data.errors],
    }
    conn.runtime.health = snapshot
    await ctx.db.update(
        "robots",
        {"health_json": json_dumps(snapshot), "health_reported_at": reported_at / 1000.0},
        "robot_id=?",
        (conn.robot_id,),
    )
    await ctx.connections.broadcast(
        "robot_health", {"robot_id": conn.robot_id, **snapshot}
    )

    alerts = _health_alerts(snapshot, ctx.settings.health_battery_low)
    new_alerts = alerts - conn.runtime.health_alerts
    conn.runtime.health_alerts = alerts
    if new_alerts:
        await ctx.orchestrator.notify_health(conn, _health_message(snapshot, new_alerts))


def _health_alerts(snapshot: dict, battery_low: float) -> set[str]:
    alerts: set[str] = set()
    percent = float((snapshot.get("battery") or {}).get("percent", 100))
    if percent < battery_low:
        alerts.add("battery_low")
    if snapshot.get("health") == "error":
        alerts.add("health_error")
    for error in snapshot.get("errors") or []:
        alerts.add(f"error:{error.get('code') or 'unknown'}")
    for component in snapshot.get("components") or []:
        if component.get("status") == "error":
            alerts.add(f"component:{component.get('name') or 'unknown'}")
    return alerts


def _health_message(snapshot: dict, alerts: set[str]) -> str:
    parts: list[str] = []
    if "battery_low" in alerts:
        percent = float((snapshot.get("battery") or {}).get("percent", 0))
        parts.append(f"电量只剩 {percent:.0f}%，请及时充电")
    codes = [item.split(":", 1)[1] for item in alerts if item.startswith("error:")]
    if codes:
        parts.append("检测到故障 " + "、".join(codes))
    components = [
        item.split(":", 1)[1] for item in alerts if item.startswith("component:")
    ]
    if components:
        parts.append("、".join(components) + " 状态异常")
    if "health_error" in alerts and not parts:
        parts.append("本体状态异常，请检查")
    return "；".join(parts) + "。" if parts else ""


async def _handle_rehello(ctx, conn: RobotConnection, hello: HelloData) -> None:
    if hello.token != ctx.settings.robot_token:
        raise ProtocolError(ErrorCode.AUTH_FAILED, "设备密钥错误")
    robot_type = (hello.robot_type or "").strip()
    if not robot_type or not ROBOT_TYPE_RE.match(robot_type):
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, "hello 缺少合法的 robot_type")
    loaded, source = ctx.profiles.get(robot_type)
    conn.robot_type = robot_type
    conn.loaded = loaded
    conn.profile = loaded.profile
    conn.profile_source = source
    await ctx.db.update(
        "robots",
        {
            "robot_type": robot_type,
            "profile_version": loaded.version,
            "profile_source": source,
            "status": "online",
            "last_seen_at": now_ts(),
        },
        "robot_id=?",
        (conn.robot_id,),
    )
    await _send_hello_ack(conn, conn.session_id or "")
    await _send_state_sync(conn)
    logger.info("机器人 %s 重新上报 robot_type=%s（%s）", conn.robot_id, robot_type, source)
