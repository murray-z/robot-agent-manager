"""一次输入多个意图的响应计划（plan）。"""
from __future__ import annotations

from tests.helpers import wait_task_status


def _index(history: list[dict], message: dict) -> int:
    for index, item in enumerate(history):
        if item is message:
            return index
    return history.index(message)


async def test_task_then_chat_plan(server, robot):
    mark = robot.mark()
    await robot.chat("前进5米并告诉我北京的天气")
    task_frame = await robot.wait_task(start=mark)
    chat_end = await robot.wait_for(
        lambda m: m.get("type") == "chat_end" and "北京" in (m.get("data") or {}).get("content", ""),
        timeout=8,
        start=mark,
    )
    assert task_frame["plan_id"]
    assert chat_end["plan_id"] == task_frame["plan_id"]
    assert task_frame["unit_seq"] == 1
    assert chat_end["unit_seq"] == 2
    assert task_frame["turn_id"] != chat_end["turn_id"]
    assert _index(robot.history, task_frame) < _index(robot.history, chat_end)
    await wait_task_status(server.rest, task_frame["data"]["task_id"], {"success"})
    done = await robot.wait_for(
        lambda m: m.get("type") == "chat_end" and "完成" in (m.get("data") or {}).get("content", ""),
        timeout=8,
        start=mark,
    )
    assert done["turn_id"] != task_frame["turn_id"]
    assert "还需要我做什么" in done["data"]["content"]


async def test_chat_then_task_plan(server, robot):
    mark = robot.mark()
    await robot.chat("告诉我上海的天气然后前进5米")
    chat_end = await robot.wait_for(
        lambda m: m.get("type") == "chat_end" and "上海" in (m.get("data") or {}).get("content", ""),
        timeout=8,
        start=mark,
    )
    task_frame = await robot.wait_task(start=mark, timeout=8)
    assert chat_end["plan_id"] == task_frame["plan_id"]
    assert chat_end["unit_seq"] == 1
    assert task_frame["unit_seq"] == 2
    assert _index(robot.history, chat_end) < _index(robot.history, task_frame)
    await wait_task_status(server.rest, task_frame["data"]["task_id"], {"success"})
