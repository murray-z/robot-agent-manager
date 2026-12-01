"""任务编排与状态机。"""
from __future__ import annotations

import asyncio

from tests.helpers import wait_task_status


async def test_serial_task_success(server, robot):
    mark = robot.mark()
    await robot.chat("前进10米，左转90度，后退5米")
    frame = await robot.wait_task()
    data = frame["data"]
    assert data["mode"] == "serial"
    assert [step["intent"] for step in data["steps"]] == ["forward", "turn_left", "backward"]
    assert data["steps"][0]["slots"]["nlg"] == "好的，向前 10 米"
    task = await wait_task_status(server.rest, data["task_id"], {"success"})
    assert [step["status"] for step in task["steps"]] == ["success", "success", "success"]
    done = await robot.wait_for(
        lambda m: m.get("type") == "chat_end"
        and "动作已经完成" in (m.get("data") or {}).get("content", ""),
        timeout=8,
        start=mark,
    )
    assert done["data"]["content"]


async def test_task_tool_call_and_robot_event_stored(server, robot):
    await robot.chat("前进2米")
    frame = await robot.wait_task()
    task_id = frame["data"]["task_id"]
    await wait_task_status(server.rest, task_id, {"success"})
    await robot.wait_for(
        lambda m: m.get("type") == "chat_end"
        and "动作已经完成" in (m.get("data") or {}).get("content", ""),
        timeout=8,
    )
    rows = await server.state.db.fetchall(
        "SELECT role, source, content, tool_name FROM messages ORDER BY created_at ASC"
    )
    sources = [row["source"] for row in rows]
    assert "tool_call" in sources
    assert "tool_result" in sources
    assert "robot_event" in sources
    assert sources.index("tool_call") < sources.index("tool_result") < sources.index("robot_event")
    tool_call = next(row for row in rows if row["source"] == "tool_call")
    assert tool_call["role"] == "assistant"
    assert tool_call["tool_name"] == "ROBOT_CONTROL"
    event = next(row for row in rows if row["source"] == "robot_event")
    assert event["role"] == "user"
    assert event["content"].startswith("【ROBOT_EVENT】")
    assert "成功" in event["content"]
    assert rows[-1]["role"] == "assistant"
    session = await server.state.db.fetchone(
        "SELECT session_id FROM tasks WHERE task_id=?", (task_id,)
    )
    history = await server.rest.get(f"/sessions/{session['session_id']}/messages")
    items = history["items"]
    assert [item["source"] for item in items][-4:] == [
        "tool_call",
        "tool_result",
        "robot_event",
        "chat",
    ]
    assert items[-4]["tool_calls"][0]["function"]["name"] == "ROBOT_CONTROL"
    assert items[-4]["role"] == "assistant"
    assert items[-3]["role"] == "tool"
    assert items[-2]["role"] == "user"
    assert items[-1]["role"] == "assistant"


async def test_parallel_task(server, robot):
    await robot.chat("前进5米的同时播放音乐")
    frame = await robot.wait_task()
    data = frame["data"]
    assert data["mode"] == "parallel"
    intents = {step["intent"] for step in data["steps"]}
    assert intents == {"forward", "play"}
    task = await wait_task_status(server.rest, data["task_id"], {"success"})
    assert task["mode"] == "parallel"


async def test_stop_with_active_task_cancels(server, robot_factory):
    robot = await robot_factory(delay=1.5)
    await robot.chat("前进10米，左转90度")
    frame = await robot.wait_task()
    task_id = frame["data"]["task_id"]
    await robot.chat("停下")
    control = await robot.wait_control()
    assert control["data"]["action"] == "cancel"
    assert control["data"]["task_id"] == task_id
    task = await wait_task_status(server.rest, task_id, {"cancelled"})
    assert all(step["status"] == "cancelled" for step in task["steps"])


async def test_stop_without_task_sends_stop_step(server, robot):
    await robot.chat("停下")
    frame = await robot.wait_task()
    steps = frame["data"]["steps"]
    assert len(steps) == 1
    assert steps[0]["domain"] == "control" and steps[0]["intent"] == "stop"
    await wait_task_status(server.rest, frame["data"]["task_id"], {"success"})


async def test_task_ack_timeout_marks_failed(server, robot_factory):
    robot = await robot_factory(ignore_tasks=True)
    await robot.chat("前进10米")
    error = await robot.wait_for(
        lambda m: m.get("type") == "error" and m["data"].get("code") == "TASK_ACK_TIMEOUT",
        timeout=8,
    )
    assert error["data"]["code"] == "TASK_ACK_TIMEOUT"
    listing = await server.rest.get("/tasks")
    assert any(
        item["status"] == "failed" and "下发确认超时" in (item.get("error") or "")
        for item in listing["items"]
    )


async def test_dropped_first_task_is_resent(server, robot_factory):
    robot = await robot_factory(drop_first_task=True)
    await robot.chat("前进10米")
    frame = await robot.wait_task(timeout=8)
    task = await wait_task_status(server.rest, frame["data"]["task_id"], {"success"})
    assert task["status"] == "success"


async def test_new_command_interrupts_running_task(server, robot_factory):
    robot = await robot_factory(delay=1.5)
    await robot.chat("前进10米")
    first = await robot.wait_task()
    first_id = first["data"]["task_id"]
    mark = robot.mark()
    await robot.chat("后退5米")
    control = await robot.wait_control(start=mark)
    second = await robot.wait_task(start=mark)
    second_id = second["data"]["task_id"]
    assert control["data"]["action"] == "cancel"
    assert control["data"]["task_id"] == first_id
    assert second_id != first_id
    await wait_task_status(server.rest, first_id, {"cancelled"})
    await wait_task_status(server.rest, second_id, {"success"})


async def test_control_nlg_is_anticipatory(server, robot_factory):
    robot = await robot_factory(auto_execute=False)
    await robot.chat("前进10米")
    await robot.wait_task()

    mark = robot.mark()
    await robot.chat("暂停")
    pause = await robot.wait_control(start=mark)
    assert pause["data"]["action"] == "pause"
    assert "已暂停" not in (pause["data"].get("nlg") or "")

    mark = robot.mark()
    await robot.chat("停下")
    cancel = await robot.wait_control(start=mark)
    assert cancel["data"]["action"] == "cancel"
    assert "已停" not in (cancel["data"].get("nlg") or "")


async def test_pause_and_resume(server, robot_factory):
    robot = await robot_factory(auto_execute=False)
    await robot.chat("前进10米")
    frame = await robot.wait_task()
    task_id = frame["data"]["task_id"]

    await robot.chat("暂停")
    control = await robot.wait_control()
    assert control["data"]["action"] == "pause"
    await wait_task_status(server.rest, task_id, {"paused"})

    await robot.chat("继续")
    control = await robot.wait_control()
    assert control["data"]["action"] == "resume"
    await wait_task_status(server.rest, task_id, {"running"})


async def test_failure_then_retry_from_failed_step(server, robot_factory):
    robot = await robot_factory(delay=0.05, fail_step=2)
    await robot.chat("前进10米，左转90度，后退5米")
    frame = await robot.wait_task()
    task_id = frame["data"]["task_id"]
    failed = await wait_task_status(server.rest, task_id, {"failed"})
    assert failed["steps"][0]["status"] == "success"
    assert failed["steps"][1]["status"] == "failed"
    assert failed["steps"][2]["status"] == "skipped"

    notice = await robot.wait_for(
        lambda m: m.get("type") == "chat_end"
        and "这次没成功" in (m.get("data") or {}).get("content", ""),
        timeout=8,
    )
    assert notice["data"]["content"]

    mark = robot.mark()
    await robot.chat("重来")
    retry_frame = await robot.wait_task(start=mark)
    retry_steps = retry_frame["data"]["steps"]
    assert [step["intent"] for step in retry_steps] == ["turn_left", "backward"]
    await wait_task_status(server.rest, retry_frame["data"]["task_id"], {"success"})


async def test_missing_slot_asks_and_pending_fills(server, robot):
    await robot.chat("前进")
    end = await robot.wait_chat_end()
    assert "多少" in end["data"]["content"] or "距离" in end["data"]["content"]
    assert not any(m.get("type") == "task" for m in robot.history)

    mark = robot.mark()
    await robot.chat("10米")
    frame = await robot.wait_task(start=mark)
    assert frame["data"]["steps"][0]["intent"] == "forward"
    assert frame["data"]["steps"][0]["slots"]["distance"] == 10
    await wait_task_status(server.rest, frame["data"]["task_id"], {"success"})


async def test_unsupported_intent_returns_chat(robot):
    await robot.chat("你会飞吗")
    end = await robot.wait_chat_end()
    assert "暂时做不到" in end["data"]["content"]
    assert not any(m.get("type") == "task" for m in robot.history)
