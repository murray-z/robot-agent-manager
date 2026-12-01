"""测试辅助：模拟机器人客户端与 REST 工具。"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Callable

import httpx
import websockets


def envelope(kind: str, type_: str, data: dict, **extra: Any) -> dict:
    payload = {
        "version": "1.0",
        "kind": kind,
        "type": type_,
        "msg_id": uuid.uuid4().hex,
        "ts": int(time.time() * 1000),
        "data": data,
    }
    payload.update(extra)
    return payload


class FakeRobot:
    """可脚本化的模拟机器人：默认自动 ack 并按步执行。"""

    def __init__(
        self,
        url: str,
        robot_id: str = "robot-test",
        robot_type: str = "default",
        user_id: str = "user-test",
        token: str = "test-robot",
        *,
        auto_ack: bool = True,
        auto_execute: bool = True,
        auto_control_ack: bool = True,
        drop_first_task: bool = False,
        ignore_tasks: bool = False,
        delay: float = 0.02,
        fail_step: int | None = None,
        close_before_step: int | None = None,
    ):
        self.url = url
        self.robot_id = robot_id
        self.robot_type = robot_type
        self.user_id = user_id
        self.token = token
        self.auto_ack = auto_ack
        self.auto_execute = auto_execute
        self.auto_control_ack = auto_control_ack
        self.drop_first_task = drop_first_task
        self.ignore_tasks = ignore_tasks
        self.delay = delay
        self.fail_step = fail_step
        self.close_before_step = close_before_step

        self.ws: websockets.WebSocketClientProtocol | None = None
        self.history: list[dict] = []
        self.session_id: str | None = None
        self.dropped = False
        self.cancelled = False
        self.paused = False
        self.current_task_id: str | None = None
        self.exec_task: asyncio.Task | None = None
        self._receiver: asyncio.Task | None = None
        self._heartbeat: asyncio.Task | None = None
        self.last_mark = 0
        self.report_seq = 0

    # ------------------------------------------------------------------
    async def connect(self) -> "FakeRobot":
        self.ws = await websockets.connect(self.url, ping_interval=None)
        await self.send(
            envelope(
                "system",
                "hello",
                {
                    "robot_id": self.robot_id,
                    "robot_type": self.robot_type,
                    "user_id": self.user_id,
                    "token": self.token,
                    "client_version": "test",
                },
            )
        )
        self._receiver = asyncio.create_task(self._receive())
        self._heartbeat = asyncio.create_task(self._heartbeat_loop())
        ack = await self.wait_for(lambda m: m.get("type") == "hello_ack", timeout=5)
        self.session_id = ack["data"].get("session_id")
        return self

    async def _heartbeat_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.4)
                await self.heartbeat()
        except Exception:
            return

    async def send(self, payload: dict) -> None:
        if self.ws is None:
            raise RuntimeError("连接未建立")
        await self.ws.send(json.dumps(payload, ensure_ascii=False))

    async def chat(self, query: str) -> None:
        self.last_mark = len(self.history)
        await self.send(envelope("chat", "chat", {"query": query, "request_id": uuid.uuid4().hex}))

    async def heartbeat(self) -> None:
        await self.send(envelope("system", "heartbeat", {"ts": int(time.time() * 1000)}))

    async def health(self, **overrides) -> None:
        data = {
            "reported_at": int(time.time() * 1000),
            "battery": {"percent": 88.0, "charging": False},
            "health": "ok",
            "components": [{"name": "lidar", "status": "ok"}],
            "resources": {"disk_free_mb": 4096},
            "errors": [],
        }
        data.update(overrides)
        await self.send(envelope("state", "robot_health", data))

    async def close(self) -> None:
        if self.exec_task and not self.exec_task.done():
            self.exec_task.cancel()
        if self._heartbeat:
            self._heartbeat.cancel()
        if self._receiver:
            self._receiver.cancel()
        if self.ws is not None:
            await self.ws.close()
            self.ws = None

    # ------------------------------------------------------------------
    async def _receive(self) -> None:
        assert self.ws is not None
        try:
            async for raw in self.ws:
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                self.history.append(message)
                self._route(message)
        except Exception:
            return

    def _route(self, message: dict) -> None:
        message_type = message.get("type")
        data = message.get("data") or {}
        if message_type == "task" and message.get("kind") == "task":
            asyncio.create_task(self._on_task(data))
        elif message_type == "task_control":
            asyncio.create_task(self._on_control(data))
        elif message_type == "state_sync":
            task = data.get("active_task")
            if task and self.auto_execute:
                asyncio.create_task(self._resume(task))

    async def _on_task(self, data: dict) -> None:
        if self.ignore_tasks:
            return
        if self.drop_first_task and not self.dropped:
            self.dropped = True
            return
        if self.auto_ack:
            await self.send(
                envelope("task", "task_ack", {"task_id": data["task_id"], "result": "ok"})
            )
        if self.auto_execute:
            self.cancelled = False
            self.current_task_id = data["task_id"]
            self.exec_task = asyncio.create_task(self._execute(data))

    async def _execute(self, task: dict) -> None:
        steps = task.get("steps") or []
        if task.get("mode") == "parallel":
            await asyncio.gather(*[self._run_step(task["task_id"], step) for step in steps])
            return
        for step in steps:
            if self.cancelled:
                return
            ok = await self._run_step(task["task_id"], step)
            if ok is False:
                return

    async def _run_step(self, task_id: str, step: dict) -> bool:
        seq = step["seq"]
        if self.close_before_step is not None and seq == self.close_before_step:
            self.close_before_step = None
            if self.ws is not None:
                await self.ws.close()
            return False
        await self._report(task_id, step["step_id"], "running", 0.0)
        await asyncio.sleep(self.delay)
        if self.cancelled:
            return False
        if self.fail_step is not None and seq == self.fail_step:
            self.fail_step = None
            await self._report(task_id, step["step_id"], "failed", 0.0, error="模拟失败")
            return False
        await self._report(task_id, step["step_id"], "success", 1.0)
        return True

    async def _resume(self, task: dict) -> None:
        steps = [
            {
                "step_id": step["step_id"],
                "seq": step["seq"],
                "domain": step["domain"],
                "intent": step["intent"],
                "slots": step.get("slots") or {},
            }
            for step in task.get("steps", [])
            if step.get("status") in {"pending", "running"}
        ]
        if not steps:
            return
        self.cancelled = False
        await self._execute(
            {"task_id": task["task_id"], "mode": task.get("mode") or "serial", "steps": steps}
        )

    async def _on_control(self, data: dict) -> None:
        action = data.get("action")
        if action == "cancel":
            self.cancelled = True
            if self.exec_task and not self.exec_task.done():
                self.exec_task.cancel()
        elif action == "pause":
            self.paused = True
        elif action == "resume":
            self.paused = False
        if self.auto_control_ack:
            await self.send(
                envelope(
                    "control",
                    "task_control_ack",
                    {"task_id": data["task_id"], "action": action, "result": "ok"},
                )
            )

    async def _report(
        self, task_id: str, step_id: str, status: str, progress: float, error: str | None = None
    ) -> None:
        if self.ws is None:
            return
        self.report_seq += 1
        data = {
            "task_id": task_id,
            "step_id": step_id,
            "report_seq": self.report_seq,
            "status": status,
            "progress": progress,
            "info": status,
        }
        if error:
            data["error_code"] = error
            data["info"] = error
        await self.send(envelope("task", "task_status", data))

    # ------------------------------------------------------------------
    async def wait_for(
        self,
        predicate: Callable[[dict], bool],
        timeout: float = 5.0,
        start: int | None = None,
    ) -> dict:
        deadline = asyncio.get_running_loop().time() + timeout
        index = self.last_mark if start is None else start
        while True:
            while index < len(self.history):
                message = self.history[index]
                index += 1
                if predicate(message):
                    return message
            if asyncio.get_running_loop().time() > deadline:
                raise asyncio.TimeoutError(
                    f"等待消息超时，已收到: {[m.get('type') for m in self.history]}"
                )
            await asyncio.sleep(0.02)

    def mark(self) -> int:
        return len(self.history)

    async def wait_chat_end(self, timeout: float = 5.0, start: int | None = None) -> dict:
        return await self.wait_for(
            lambda m: m.get("type") == "chat_end", timeout=timeout, start=start
        )

    async def wait_task(self, timeout: float = 5.0, start: int | None = None) -> dict:
        return await self.wait_for(
            lambda m: m.get("type") == "task" and m.get("kind") == "task",
            timeout=timeout,
            start=start,
        )

    async def wait_control(self, timeout: float = 5.0, start: int | None = None) -> dict:
        return await self.wait_for(
            lambda m: m.get("type") == "task_control", timeout=timeout, start=start
        )


class RestClient:
    def __init__(self, base_url: str, token: str = "test-admin"):
        self.client = httpx.AsyncClient(
            base_url=base_url, headers={"X-Admin-Token": token}, timeout=5.0
        )

    async def get(self, path: str, **kwargs) -> dict:
        response = await self.client.get(path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def post(self, path: str, **kwargs) -> dict:
        response = await self.client.post(path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def delete(self, path: str, **kwargs) -> dict:
        response = await self.client.delete(path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def raw_get(self, path: str, **kwargs) -> httpx.Response:
        return await self.client.get(path, **kwargs)

    async def close(self) -> None:
        await self.client.aclose()


async def wait_task_status(
    rest: RestClient,
    task_id: str,
    statuses: set[str],
    timeout: float = 8.0,
) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    last: dict | None = None
    while asyncio.get_running_loop().time() <= deadline:
        last = await rest.get(f"/tasks/{task_id}")
        if last.get("status") in statuses:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"任务 {task_id} 未进入 {statuses}，最后状态: {last}")
