"""连接与鉴权。"""
from __future__ import annotations

import asyncio
import json

import pytest
import websockets

from tests.helpers import FakeRobot, envelope


async def test_hello_exact_profile(robot_factory):
    robot = await robot_factory(robot_type="wheeled_v1")
    ack = await robot.wait_for(lambda m: m.get("type") == "hello_ack")
    data = ack["data"]
    assert data["profile_source"] == "exact"
    assert data["robot_type"] == "wheeled_v1"
    assert data["profile_version"] == "1.2.0"
    assert data["session_id"]


async def test_hello_fallback_profile(robot_factory):
    robot = await robot_factory(robot_type="alien_9000")
    ack = await robot.wait_for(lambda m: m.get("type") == "hello_ack")
    data = ack["data"]
    assert data["profile_source"] == "fallback"
    assert data["robot_type"] == "default"


async def test_auth_failed(server):
    async with websockets.connect(server.ws_url, ping_interval=None) as ws:
        await ws.send(
            json.dumps(
                envelope(
                    "system",
                    "hello",
                    {
                        "robot_id": "bad-robot",
                        "robot_type": "default",
                        "user_id": "bad-user",
                        "token": "wrong",
                    },
                )
            )
        )
        raw = await asyncio.wait_for(ws.recv(), timeout=3)
        message = json.loads(raw)
        assert message["type"] == "error"
        assert message["data"]["code"] == "AUTH_FAILED"


async def test_heartbeat_ack(robot):
    await robot.heartbeat()
    ack = await robot.wait_for(lambda m: m.get("type") == "heartbeat_ack")
    assert ack["data"]["ts"] > 0


async def test_connection_replaced(server, robot_factory):
    first = await robot_factory(robot_id="same-robot")
    second = await robot_factory(robot_id="same-robot")
    error = await first.wait_for(
        lambda m: m.get("type") == "error" and m["data"].get("code") == "CONN_REPLACED"
    )
    assert error["data"]["code"] == "CONN_REPLACED"
    # 新连接仍可用
    await second.chat("你好")
    await second.wait_chat_end()


async def test_duplicate_msg_id_ignored(robot):
    payload = envelope("chat", "chat", {"query": "你好"})
    mark = robot.mark()
    await robot.send(payload)
    await robot.send(payload)
    await robot.wait_chat_end(start=mark)
    await asyncio.sleep(0.3)
    ends = [m for m in robot.history[mark:] if m.get("type") == "chat_end"]
    assert len(ends) == 1


async def test_robot_state_and_sync(robot):
    await robot.send(
        envelope(
            "state",
            "robot_state",
            {"pose": {"x": 1.0, "y": 2.0, "yaw": 0.0}, "battery": 88.0, "state": "idle"},
        )
    )
    await asyncio.sleep(0.2)
    await robot.send(envelope("system", "sync_request", {"last_msg_id": None}))
    sync = await robot.wait_for(
        lambda m: m.get("type") == "state_sync" and m["data"].get("session_id")
    )
    assert sync["data"]["session_id"] == robot.session_id
