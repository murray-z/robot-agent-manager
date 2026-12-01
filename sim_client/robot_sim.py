"""机器人模拟客户端：连接云端 WSS、执行任务、上报状态。

示例：
    python -m sim_client.robot_sim --robot-type wheeled_v1 \
        --script "前进10米，左转90度，后退5米"
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import sys
import time
import uuid

import websockets

PROTOCOL_VERSION = "1.0"

STATE_IDLE = "idle"
STATE_EXECUTING = "executing"
STATE_PAUSED = "paused"


def envelope(kind: str, type_: str, data: dict, *, turn_id: str | None = None) -> dict:
    payload = {
        "version": PROTOCOL_VERSION,
        "kind": kind,
        "type": type_,
        "msg_id": uuid.uuid4().hex,
        "ts": int(time.time() * 1000),
        "data": data,
    }
    if turn_id:
        payload["turn_id"] = turn_id
    return payload


class RobotSim:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.ws: websockets.WebSocketClientProtocol | None = None
        self.session_id: str | None = None
        self.state = STATE_IDLE
        self.battery = max(0.0, min(100.0, float(args.battery)))
        self.pose = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.running = True
        self.current_task: dict | None = None
        self.executor: asyncio.Task | None = None
        self.cancel_event = asyncio.Event()
        self.paused = False
        self.drop_first_task = args.drop_first_task
        self.dropped_once = False
        self.no_control_ack = args.no_control_ack
        self.disconnect_before_step = args.disconnect_before_step
        self.speed = max(args.speed, 0.01)
        self.report_seq = 0

    # ------------------------------------------------------------------
    async def run(self) -> None:
        attempt = 0
        while self.running:
            try:
                await self._connect_once()
                attempt = 0
            except (OSError, websockets.WebSocketException) as exc:
                attempt += 1
                print(f"[sim] 连接失败({attempt}): {exc}", file=sys.stderr)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[sim] 连接异常: {exc}", file=sys.stderr)
            if not self.running:
                break
            print("[sim] 2 秒后重连…")
            await asyncio.sleep(2)

    async def _connect_once(self) -> None:
        print(f"[sim] 连接 {self.args.url}")
        async with websockets.connect(self.args.url, ping_interval=None) as ws:
            self.ws = ws
            await self._send(
                envelope(
                    "system",
                    "hello",
                    {
                        "robot_id": self.args.robot_id,
                        "robot_type": self.args.robot_type,
                        "user_id": self.args.user_id,
                        "token": self.args.token,
                        "client_version": "sim-1.0",
                    },
                )
            )
            heartbeat = asyncio.create_task(self._heartbeat())
            state_task = asyncio.create_task(self._state_loop())
            health_task = asyncio.create_task(self._health_loop())
            tasks: list[asyncio.Task] = []
            try:
                if self.args.script:
                    tasks.append(asyncio.create_task(self._script_loop()))
                if self.args.interactive:
                    tasks.append(asyncio.create_task(self._interactive_loop()))
                async for raw in ws:
                    await self._on_message(raw)
            finally:
                for task in [heartbeat, state_task, health_task, *tasks]:
                    task.cancel()
                for task in [heartbeat, state_task, health_task, *tasks]:
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                self.ws = None

    async def _send(self, payload: dict) -> None:
        ws = self.ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps(payload, ensure_ascii=False))
        except Exception as exc:
            print(f"[sim] 发送失败: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------
    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(15)
            await self._send(envelope("system", "heartbeat", {"ts": int(time.time() * 1000)}))

    async def _state_loop(self) -> None:
        while True:
            await asyncio.sleep(5)
            self.battery = max(5.0, self.battery - random.uniform(0, 0.05))
            await self._send(
                envelope(
                    "state",
                    "robot_state",
                    {"pose": self.pose, "battery": round(self.battery, 1), "state": self.state},
                )
            )

    async def _health_loop(self) -> None:
        await self._send_health()
        while True:
            await asyncio.sleep(max(self.args.health_interval, 1.0))
            await self._send_health()

    async def _send_health(self) -> None:
        await self._send(
            envelope(
                "state",
                "robot_health",
                {
                    "reported_at": int(time.time() * 1000),
                    "battery": {
                        "percent": round(self.battery, 1),
                        "charging": False,
                        "voltage": round(21.0 + 3.4 * self.battery / 100, 1),
                    },
                    "health": "error" if self.state == "error" else "ok",
                    "components": [
                        {"name": "lidar", "status": "ok", "detail": ""},
                        {"name": "wheels", "status": "ok", "detail": ""},
                    ],
                    "resources": {"disk_free_mb": 4096, "cpu_temp_c": 45.0},
                    "errors": [],
                },
            )
        )

    async def _script_loop(self) -> None:
        await asyncio.sleep(1.0)
        for line in self.args.script.split("|"):
            line = line.strip()
            if not line:
                continue
            await asyncio.sleep(self.args.script_interval)
            print(f"[sim] 发送对话: {line}")
            await self._send(
                envelope("chat", "chat", {"query": line, "session_id": self.session_id})
            )

    async def _interactive_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                await asyncio.sleep(0.2)
                continue
            line = line.strip()
            if line in {"exit", "quit"}:
                self.running = False
                break
            if not line:
                continue
            await self._send(
                envelope("chat", "chat", {"query": line, "session_id": self.session_id})
            )

    # ------------------------------------------------------------------
    async def _on_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            print(f"[sim] 非法消息: {raw[:120]}")
            return
        kind = msg.get("kind")
        type_ = msg.get("type")
        data = msg.get("data") or {}
        if kind == "system":
            if type_ == "hello_ack":
                self.session_id = data.get("session_id")
                print(
                    f"[sim] 握手成功 session={self.session_id} "
                    f"type={data.get('robot_type')} profile={data.get('profile_version')}"
                    f"({data.get('profile_source')})"
                )
            elif type_ == "heartbeat_ack":
                pass
            elif type_ == "error":
                print(f"[sim] 错误 {data.get('code')}: {data.get('message')}")
            return
        if kind == "state" and type_ == "state_sync":
            task = data.get("active_task")
            if task:
                print(f"[sim] 对账发现活动任务 {task['task_id']} status={task['status']}")
                await self._resume_task(task)
            return
        if kind == "chat":
            if type_ == "chat_delta":
                print(data.get("delta", ""), end="", flush=True)
            elif type_ == "chat_end":
                print(
                    f"\n[sim] 播报结束 turn={msg.get('turn_id')} "
                    f"interrupted={data.get('interrupted', False)} "
                    f"sources={len(data.get('sources') or [])}"
                )
            return
        if kind == "task" and type_ == "task":
            await self._on_task(data)
            return
        if kind == "control" and type_ == "task_control":
            await self._on_control(data)
            return

    # ------------------------------------------------------------------
    async def _on_task(self, data: dict) -> None:
        task_id = data["task_id"]
        if self.drop_first_task and not self.dropped_once:
            self.dropped_once = True
            print(f"[sim] 故意丢弃首个 task 帧 {task_id}")
            return
        await self._send(envelope("task", "task_ack", {"task_id": task_id, "result": "ok"}))
        print(
            f"[sim] 收到任务 {task_id} mode={data.get('mode')} "
            f"steps={len(data.get('steps') or [])}"
        )
        await self._start_execution(data)

    async def _resume_task(self, task: dict) -> None:
        steps = [
            {
                "step_id": step["step_id"],
                "seq": step["seq"],
                "domain": step["domain"],
                "intent": step["intent"],
                "slots": step.get("slots") or {},
                "timeout_ms": step.get("timeout_ms") or 60000,
            }
            for step in task.get("steps", [])
            if step.get("status") in {"pending", "running"}
        ]
        if not steps:
            return
        await self._start_execution(
            {"task_id": task["task_id"], "mode": task.get("mode") or "serial", "steps": steps}
        )

    async def _start_execution(self, task: dict) -> None:
        if self.executor and not self.executor.done():
            print("[sim] 已有任务在执行，先停止旧任务")
            self.cancel_event.set()
            with contextlib.suppress(asyncio.CancelledError):
                await self.executor
        self.cancel_event = asyncio.Event()
        self.paused = False
        self.current_task = task
        self.state = STATE_EXECUTING
        self.executor = asyncio.create_task(self._execute(task))

    async def _execute(self, task: dict) -> None:
        steps = task.get("steps") or []
        mode = task.get("mode", "serial")
        try:
            if mode == "parallel":
                await asyncio.gather(
                    *[self._run_step(task["task_id"], step) for step in steps],
                    return_exceptions=True,
                )
            else:
                for step in steps:
                    if self.cancel_event.is_set():
                        break
                    await self._run_step(task["task_id"], step)
                    print(f"[sim] 步骤 {step['seq']} 完成")
        finally:
            self.current_task = None
            if self.state != STATE_IDLE:
                self.state = STATE_IDLE

    async def _run_step(self, task_id: str, step: dict) -> None:
        step_id = step["step_id"]
        seq = step["seq"]
        slots = dict(step.get("slots") or {})
        nlg = slots.pop("nlg", None)
        if nlg:
            print(f"[sim] 播报垫句: {nlg}（不传给执行器）")
        if self.disconnect_before_step and seq == self.disconnect_before_step:
            print(f"[sim] 在步骤 {seq} 前主动断线，模拟两步之间断连")
            self.disconnect_before_step = None
            ws = self.ws
            if ws is not None:
                await ws.close(code=4000, reason="sim disconnect")
            return
        await self._report(task_id, step_id, "running", 0, f"开始 {step['intent']}")
        duration = self._duration(step)
        elapsed = 0.0
        while elapsed < duration:
            if self.cancel_event.is_set():
                await self._report(task_id, step_id, "cancelled", elapsed / duration, "已急停")
                return
            while self.paused and not self.cancel_event.is_set():
                await asyncio.sleep(0.2)
            await asyncio.sleep(0.5)
            elapsed += 0.5
            await self._report(
                task_id, step_id, "running", min(elapsed / duration, 0.99), "执行中"
            )
        if self.cancel_event.is_set():
            await self._report(task_id, step_id, "cancelled", 1.0, "已急停")
            return
        self._apply_motion(step)
        await self._report(task_id, step_id, "success", 1.0, f"{step['intent']} 完成")

    def _duration(self, step: dict) -> float:
        slots = step.get("slots") or {}
        if step["intent"] in {"forward", "backward"}:
            base = float(slots.get("distance") or 1) * 0.2
        elif step["intent"] in {"turn_left", "turn_right", "spin"}:
            base = float(slots.get("angle") or 90) * 0.01
        elif step["intent"] == "navigate":
            base = 2.0
        elif step["intent"] in {"play", "pause", "stop"} and step["domain"] == "music":
            base = 1.5
        else:
            base = 0.5
        base = max(base, 0.4)
        return base / self.speed

    def _apply_motion(self, step: dict) -> None:
        slots = step.get("slots") or {}
        if step["intent"] in {"forward", "backward"}:
            distance = float(slots.get("distance") or 1)
            sign = 1 if step["intent"] == "forward" else -1
            self.pose["x"] += sign * distance
        elif step["intent"] == "turn_left":
            self.pose["yaw"] += float(slots.get("angle") or 90) * 3.14159 / 180
        elif step["intent"] == "turn_right":
            self.pose["yaw"] -= float(slots.get("angle") or 90) * 3.14159 / 180

    async def _report(
        self, task_id: str, step_id: str, status: str, progress: float, info: str
    ) -> None:
        self.report_seq += 1
        await self._send(
            envelope(
                "task",
                "task_status",
                {
                    "task_id": task_id,
                    "step_id": step_id,
                    "report_seq": self.report_seq,
                    "status": status,
                    "progress": round(progress, 2),
                    "info": info,
                },
            )
        )

    # ------------------------------------------------------------------
    async def _on_control(self, data: dict) -> None:
        action = data.get("action")
        task_id = data.get("task_id")
        if action == "cancel":
            print(f"[sim] 收到取消 {task_id}，急停")
            self.cancel_event.set()
        elif action == "pause":
            print(f"[sim] 收到暂停 {task_id}")
            self.paused = True
            self.state = STATE_PAUSED
        elif action == "resume":
            print(f"[sim] 收到继续 {task_id}")
            self.paused = False
            self.state = STATE_EXECUTING
        if self.no_control_ack:
            print("[sim] 故意不回 task_control_ack")
            return
        await self._send(
            envelope(
                "control",
                "task_control_ack",
                {"task_id": task_id, "action": action, "result": "ok"},
            )
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="机器人模拟客户端")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/robot")
    parser.add_argument("--robot-id", default="robot-001")
    parser.add_argument("--robot-type", default="default")
    parser.add_argument("--user-id", default="user-001")
    parser.add_argument("--token", default="robot-dev-token")
    parser.add_argument("--script", default="", help="用 | 分隔多条 query")
    parser.add_argument("--script-interval", type=float, default=3.0)
    parser.add_argument("--speed", type=float, default=1.0, help="模拟执行速度倍率")
    parser.add_argument("--battery", type=float, default=92.0, help="初始电量百分比")
    parser.add_argument(
        "--health-interval", type=float, default=300.0, help="本体健康上报周期（秒）"
    )
    parser.add_argument("--interactive", action="store_true", help="从 stdin 读取对话")
    parser.add_argument("--drop-first-task", action="store_true", help="丢弃首个 task 帧")
    parser.add_argument("--no-control-ack", action="store_true", help="不回控制回执")
    parser.add_argument("--disconnect-before-step", type=int, default=0)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    sim = RobotSim(args)
    try:
        asyncio.run(sim.run())
    except KeyboardInterrupt:
        print("\n[sim] 已退出")


if __name__ == "__main__":
    main()
