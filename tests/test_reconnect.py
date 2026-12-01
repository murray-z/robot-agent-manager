"""断线重连与状态对账。"""
from __future__ import annotations

import asyncio

from tests.helpers import wait_task_status


async def test_reconnect_between_steps_resumes(server, robot_factory):
    robot = await robot_factory(robot_id="reconnect-1", delay=0.05, close_before_step=2)
    await robot.chat("前进5米，左转90度")
    frame = await robot.wait_task()
    task_id = frame["data"]["task_id"]

    # 端侧在两步之间断线，云端超时判定离线并把任务置 interrupted
    await wait_task_status(server.rest, task_id, {"interrupted"}, timeout=8)

    robot2 = await robot_factory(robot_id="reconnect-1")
    sync = await robot2.wait_for(
        lambda m: m.get("type") == "state_sync"
        and (m.get("data") or {}).get("active_task") is not None,
        timeout=8,
    )
    assert sync["data"]["active_task"]["task_id"] == task_id

    task = await wait_task_status(server.rest, task_id, {"success"}, timeout=8)
    assert [step["status"] for step in task["steps"]] == ["success", "success"]


async def test_robot_offline_marks_interrupted(server, robot_factory):
    robot = await robot_factory(robot_id="offline-1", delay=2.0)
    await robot.chat("前进10米")
    frame = await robot.wait_task()
    task_id = frame["data"]["task_id"]
    await robot.close()

    task = await wait_task_status(server.rest, task_id, {"interrupted"}, timeout=8)
    assert task["status"] == "interrupted"
    robot_info = await server.rest.get("/admin/robots/offline-1")
    assert robot_info["online"] is False
