"""本体资源状态：快照持久化、字段校验与阈值告警。"""

from __future__ import annotations

import asyncio

from tests.helpers import envelope


async def test_health_snapshot_persisted(robot, server):
    await robot.wait_chat_end()  # 消费开场白
    await robot.health(battery={"percent": 77.5, "charging": True}, health="degraded")

    body = await server.rest.get(f"/admin/robots/{robot.robot_id}")
    assert body["health"]["health"] == "degraded"
    assert body["health"]["battery"]["percent"] == 77.5
    assert body["health_stale"] is False


async def test_health_invalid_field_rejected(robot):
    await robot.send(envelope("state", "robot_health", {"health": "broken"}))
    error = await robot.wait_for(lambda m: m.get("type") == "error", timeout=3)
    assert error["data"]["code"] == "PROTOCOL_INVALID"


async def test_low_battery_alert_only_once(robot):
    await robot.wait_chat_end()  # 消费开场白

    start = robot.mark()
    await robot.health(battery={"percent": 10.0})
    notice = await robot.wait_chat_end(start=start)
    assert "电量" in notice["data"]["content"]

    # 同一告警未恢复前不重复播报
    mark = robot.mark()
    await robot.health(battery={"percent": 9.0})
    await asyncio.sleep(0.3)
    assert not [m for m in robot.history[mark:] if m.get("type") == "chat_end"]
