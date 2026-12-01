"""本体状态查询 Agent：电量、健康与故障。"""

from __future__ import annotations


async def test_battery_query_returns_reported_value(robot):
    await robot.wait_chat_end()  # 消费开场白
    await robot.health(battery={"percent": 63.0, "charging": False})

    start = robot.mark()
    await robot.chat("电量还剩多少")
    end = await robot.wait_chat_end(start=start)
    assert "63%" in end["data"]["content"]


async def test_fault_query_lists_error_code(robot):
    await robot.wait_chat_end()
    await robot.health(
        health="error",
        battery={"percent": 80.0},
        errors=[{"code": "E102", "message": "右轮电机过热"}],
    )
    await robot.wait_chat_end()  # 消费健康告警播报

    start = robot.mark()
    await robot.chat("现在有没有故障")
    end = await robot.wait_chat_end(start=start)
    assert "E102" in end["data"]["content"]


async def test_voltage_question_uses_reported_value(robot):
    await robot.wait_chat_end()
    await robot.health(battery={"percent": 80.0, "voltage": 24.1})

    start = robot.mark()
    await robot.chat("你电压多少")
    end = await robot.wait_chat_end(start=start)
    assert "24.1" in end["data"]["content"]
