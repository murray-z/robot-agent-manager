"""任务生命周期：下发、确认重发、状态机、控制与超时兜底。"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.core.connection import ConnectionManager, RobotConnection
from app.db.database import Database
from app.protocol.envelope import build_envelope
from app.protocol.errors import ErrorCode
from app.services.commands import TaskDraftResult
from app.utils import json_dumps, json_loads, new_id, now_ts

logger = logging.getLogger(__name__)

TERMINAL = {"success", "failed", "cancelled", "timeout"}
ACTIVE_STATUSES = ("created", "dispatched", "running", "paused", "interrupted")


@dataclass
class DispatchResult:
    task_id: str | None = None
    error: str | None = None
    error_code: str | None = None


class TaskService:
    def __init__(self, settings: Settings, db: Database, connections: ConnectionManager):
        self.settings = settings
        self.db = db
        self.connections = connections

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    async def get_task(self, task_id: str) -> dict | None:
        return await self.db.fetchone("SELECT * FROM tasks WHERE task_id=?", (task_id,))

    async def get_steps(self, task_id: str) -> list[dict]:
        return await self.db.fetchall(
            "SELECT * FROM task_steps WHERE task_id=? ORDER BY seq ASC", (task_id,)
        )

    async def task_public(self, task_id: str) -> dict | None:
        task = await self.get_task(task_id)
        if task is None:
            return None
        steps = await self.get_steps(task_id)
        return {
            "task_id": task["task_id"],
            "turn_id": task.get("turn_id"),
            "plan_id": task.get("plan_id"),
            "unit_seq": task.get("unit_seq"),
            "agent": task.get("agent"),
            "robot_id": task.get("robot_id"),
            "robot_type": task.get("robot_type"),
            "mode": task.get("mode"),
            "status": task.get("status"),
            "error": task.get("error"),
            "created_at": task.get("created_at"),
            "finished_at": task.get("finished_at"),
            "steps": [
                {
                    "step_id": step["step_id"],
                    "seq": step["seq"],
                    "domain": step["domain"],
                    "intent": step["intent"],
                    "resource": step.get("resource"),
                    "slots": json_loads(step.get("slots"), {}),
                    "status": step["status"],
                    "progress": step.get("progress"),
                    "timeout_ms": step.get("timeout_ms"),
                    "error": step.get("error"),
                    "started_at": step.get("started_at"),
                    "finished_at": step.get("finished_at"),
                }
                for step in steps
            ],
        }

    async def list_tasks(
        self, robot_id: str | None = None, limit: int = 20, offset: int = 0
    ) -> list[dict]:
        if robot_id:
            rows = await self.db.fetchall(
                "SELECT * FROM tasks WHERE robot_id=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (robot_id, limit, offset),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        result = []
        for row in rows:
            steps = await self.get_steps(row["task_id"])
            result.append(
                {
                    **{key: value for key, value in row.items() if key != "draft"},
                    "steps": [
                        {
                            "step_id": step["step_id"],
                            "seq": step["seq"],
                            "domain": step["domain"],
                            "intent": step["intent"],
                            "status": step["status"],
                            "progress": step.get("progress"),
                        }
                        for step in steps
                    ],
                }
            )
        return result

    async def active_task_info(self, robot_id: str) -> dict | None:
        conn = self.connections.get_any(robot_id)
        task_id = conn.runtime.active_task_id if conn else None
        if task_id is None:
            row = await self.db.fetchone(
                "SELECT task_id, status FROM tasks WHERE robot_id=? AND status IN "
                "('created','dispatched','running','paused','interrupted') "
                "ORDER BY created_at DESC LIMIT 1",
                (robot_id,),
            )
            if row is None:
                return None
            task_id = row["task_id"]
        task = await self.task_public(task_id)
        if task is None:
            return None
        if task["status"] in TERMINAL:
            if conn and conn.runtime.active_task_id == task_id:
                conn.runtime.active_task_id = None
            return None
        steps = task["steps"]
        done = sum(1 for step in steps if step["status"] == "success")
        current = next(
            (step["step_id"] for step in steps if step["status"] == "running"),
            next((step["step_id"] for step in steps if step["status"] == "pending"), "无"),
        )
        task["total_steps"] = len(steps)
        task["done_steps"] = done
        task["current_step"] = current
        return task

    # ------------------------------------------------------------------
    # 下发
    # ------------------------------------------------------------------
    async def dispatch(
        self,
        conn: RobotConnection,
        draft: TaskDraftResult,
        turn_id: str,
        plan_id: str | None,
        unit_seq: int,
        agent_name: str,
    ) -> DispatchResult:
        task_id = new_id("task")
        timestamp = now_ts()
        await self.db.insert(
            "tasks",
            {
                "task_id": task_id,
                "turn_id": turn_id,
                "plan_id": plan_id,
                "unit_seq": unit_seq,
                "agent": agent_name,
                "session_id": conn.session_id,
                "robot_id": conn.robot_id,
                "robot_type": conn.robot_type,
                "profile_version": conn.profile_version,
                "profile_source": conn.profile_source,
                "mode": draft.mode,
                "status": "created",
                "draft": json_dumps(draft.steps),
                "created_at": timestamp,
            },
        )
        for step in draft.steps:
            await self.db.insert(
                "task_steps",
                {
                    "step_id": f"{task_id}_{step['step_id']}",
                    "task_id": task_id,
                    "seq": step["seq"],
                    "domain": step["domain"],
                    "intent": step["intent"],
                    "resource": step.get("resource") or step["domain"],
                    "slots": json_dumps(step.get("slots") or {}),
                    "status": "pending",
                    "progress": 0,
                    "timeout_ms": step.get("timeout_ms") or 60000,
                },
            )
        conn.runtime.active_task_id = task_id

        frame_steps = []
        for step in draft.steps:
            frame_steps.append(
                {
                    "step_id": f"{task_id}_{step['step_id']}",
                    "seq": step["seq"],
                    "domain": step["domain"],
                    "intent": step["intent"],
                    "slots": step.get("slots") or {},
                    "timeout_ms": step.get("timeout_ms") or 60000,
                }
            )
        payload = build_envelope(
            "task",
            "task",
            {"task_id": task_id, "mode": draft.mode, "steps": frame_steps},
            turn_id=turn_id,
            plan_id=plan_id if plan_id else None,
            unit_seq=unit_seq if plan_id else None,
        )

        last_ack: dict | None = None
        for attempt in range(1, self.settings.task_ack_retries + 1):
            key = f"{task_id}:task"
            event = conn.runtime.prepare_ack(key)
            sent = await conn.send(payload)
            if not sent:
                await self._finalize(task_id, "failed", "机器人连接已断开")
                return DispatchResult(
                    error="机器人连接已断开", error_code=ErrorCode.ROBOT_OFFLINE
                )
            try:
                await asyncio.wait_for(event.wait(), timeout=self.settings.task_ack_timeout)
                last_ack = conn.runtime.take_ack(key)
            except asyncio.TimeoutError:
                last_ack = None
            if last_ack is not None:
                break
            logger.warning(
                "任务 %s 第 %d 次下发未收到 task_ack，准备重发", task_id, attempt
            )

        if last_ack is None:
            await self._finalize(
                task_id, "failed", f"任务下发确认超时（{self.settings.task_ack_retries} 次）"
            )
            await conn.send_error(
                ErrorCode.TASK_ACK_TIMEOUT,
                f"任务 {task_id} 下发 {self.settings.task_ack_retries} 次未收到 task_ack，已置为 failed",
            )
            return DispatchResult(
                error="任务下发确认超时", error_code=ErrorCode.TASK_ACK_TIMEOUT
            )
        if last_ack.get("result") == "failed":
            error = last_ack.get("error") or "端侧拒绝任务"
            await self._finalize(task_id, "failed", error)
            return DispatchResult(error=error, error_code=None)

        await self.db.update(
            "tasks",
            {"status": "dispatched", "ack_at": now_ts()},
            "task_id=?",
            (task_id,),
        )
        await self._broadcast_task(task_id)
        logger.info("任务 %s 已下发并被确认（%s）", task_id, last_ack.get("result"))
        return DispatchResult(task_id=task_id)

    # ------------------------------------------------------------------
    # 上行处理
    # ------------------------------------------------------------------
    async def handle_ack(self, robot_id: str, data: Any) -> None:
        conn = self.connections.get_any(robot_id)
        if conn is None:
            return
        result = {"result": data.result, "error": data.error}
        conn.runtime.set_ack(f"{data.task_id}:task", result)
        if data.result == "failed":
            await self._finalize(data.task_id, "failed", data.error or "端侧拒绝任务")

    async def handle_status(self, robot_id: str, data: Any) -> None:
        task = await self.db.fetchone(
            "SELECT * FROM tasks WHERE task_id=? AND robot_id=?", (data.task_id, robot_id)
        )
        if task is None:
            logger.warning("收到未知任务状态: %s", data.task_id)
            return
        if task["status"] in TERMINAL:
            logger.info("忽略已终态任务 %s 的迟到状态上报", data.task_id)
            return
        step = await self.db.fetchone(
            "SELECT * FROM task_steps WHERE task_id=? AND step_id=?",
            (data.task_id, data.step_id),
        )
        if step is None:
            logger.warning("收到未知步骤状态: %s/%s", data.task_id, data.step_id)
            return
        incoming_seq = int(data.report_seq or 0)
        stored_seq = int(step.get("report_seq") or 0)
        if stored_seq and incoming_seq and incoming_seq <= stored_seq:
            logger.info(
                "忽略过期状态上报 task=%s step=%s seq=%s<=%s",
                data.task_id,
                data.step_id,
                incoming_seq,
                stored_seq,
            )
            return
        timestamp = now_ts()
        updates: dict[str, Any] = {
            "status": data.status,
            "progress": float(data.progress or 0),
            "report_seq": data.report_seq,
        }
        if data.status == "running" and not step.get("started_at"):
            updates["started_at"] = timestamp
        if data.status in {"success", "failed", "cancelled", "skipped", "timeout", "interrupted"}:
            updates["finished_at"] = timestamp
        if data.status == "failed" and data.error_code:
            updates["error"] = data.error_code
        await self.db.update(
            "task_steps", updates, "task_id=? AND step_id=?", (data.task_id, data.step_id)
        )

        if data.status == "running":
            await self.db.update(
                "tasks", {"status": "running", "error": None}, "task_id=?", (data.task_id,)
            )
        elif data.status == "success":
            steps = await self.get_steps(data.task_id)
            if all(item["status"] in {"success", "skipped"} for item in steps):
                await self._finalize(data.task_id, "success")
                return
        elif data.status == "failed":
            await self._finalize(
                data.task_id, "failed", data.info or data.error_code or "步骤执行失败"
            )
            return
        elif data.status == "timeout":
            await self._finalize(data.task_id, "timeout", data.info or "步骤执行超时")
            return
        elif data.status == "interrupted":
            await self._finalize(data.task_id, "interrupted", data.info or "连接中断")
            return
        elif data.status == "cancelled":
            steps = await self.get_steps(data.task_id)
            if all(item["status"] in {"cancelled", "success", "skipped"} for item in steps):
                await self._finalize(data.task_id, "cancelled")
                return
        await self._broadcast_task(data.task_id)

    async def handle_control_ack(self, robot_id: str, data: Any) -> None:
        conn = self.connections.get_any(robot_id)
        if conn is None:
            return
        conn.runtime.set_ack(
            f"{data.task_id}:control:{data.action}",
            {"result": data.result, "error": data.error},
        )
        if data.result == "failed":
            logger.warning(
                "任务控制失败 task=%s action=%s error=%s",
                data.task_id,
                data.action,
                data.error,
            )
            await self.connections.broadcast(
                "task_control_failed",
                {"task_id": data.task_id, "action": data.action, "error": data.error},
            )

    # ------------------------------------------------------------------
    # 控制
    # ------------------------------------------------------------------
    async def send_control(
        self,
        conn: RobotConnection,
        action: str,
        task_id: str,
        nlg: str = "",
        reason: str = "",
        turn_id: str | None = None,
    ) -> bool:
        task = await self.get_task(task_id)
        if task is None or task["robot_id"] != conn.robot_id:
            return False
        if task["status"] in TERMINAL:
            return False
        if action == "cancel" and task["status"] == "interrupted":
            # 已断连中断的任务无需再下发控制，直接作废
            await self._finalize(task_id, "cancelled", reason or "任务已中断，直接作废")
            return True
        data: dict[str, Any] = {"task_id": task_id, "action": action}
        if nlg:
            data["nlg"] = nlg
        if reason:
            data["reason"] = reason
        payload = build_envelope("control", "task_control", data, turn_id=turn_id)
        key = f"{task_id}:control:{action}"
        acked = False
        for attempt in range(1, self.settings.control_ack_retries + 1):
            event = conn.runtime.prepare_ack(key)
            sent = await conn.send(payload)
            if not sent:
                break
            try:
                await asyncio.wait_for(event.wait(), timeout=self.settings.control_ack_timeout)
                result = conn.runtime.take_ack(key) or {}
            except asyncio.TimeoutError:
                logger.warning(
                    "任务控制 %s/%s 第 %d 次未收到 ack", task_id, action, attempt
                )
                continue
            if result.get("result") == "ok":
                acked = True
                break
            logger.warning(
                "任务控制 %s/%s 被拒绝: %s", task_id, action, result.get("error")
            )
            return False

        if not acked:
            await self.connections.broadcast(
                "task_control_unacked", {"task_id": task_id, "action": action}
            )
            return False

        if action == "cancel":
            await self._finalize(task_id, "cancelled", reason or None)
        elif action == "pause":
            await self.db.update(
                "tasks",
                {"status": "paused", "paused_at": now_ts()},
                "task_id=?",
                (task_id,),
            )
            await self._broadcast_task(task_id)
        elif action == "resume":
            await self.db.update(
                "tasks", {"status": "running", "paused_at": None}, "task_id=?", (task_id,)
            )
            await self._broadcast_task(task_id)
        return True

    async def cancel_active(
        self, conn: RobotConnection, nlg: str = "好的，这就停下", reason: str = "interrupted_by_user"
    ) -> bool:
        active = await self.active_task_info(conn.robot_id)
        if active is None:
            return True
        return await self.send_control(conn, "cancel", active["task_id"], nlg=nlg, reason=reason)

    # ------------------------------------------------------------------
    # 等待与状态对账
    # ------------------------------------------------------------------
    async def wait_terminal(self, robot_id: str, task_id: str, timeout: float) -> dict | None:
        conn = self.connections.get_any(robot_id)
        event = conn.runtime.task_event(task_id) if conn else None
        if event is not None and not event.is_set():
            try:
                await asyncio.wait_for(event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning("等待任务 %s 进入终态超时", task_id)
        return await self.get_task(task_id)

    async def state_sync_payload(
        self, conn: RobotConnection, last_msg_id: str | None = None
    ) -> dict:
        active = await self.active_task_info(conn.robot_id)
        return {
            "active_task": active,
            "session_id": conn.session_id,
            "last_msg_id": last_msg_id or conn.runtime.last_msg_id,
        }

    # ------------------------------------------------------------------
    # 断线与兜底
    # ------------------------------------------------------------------
    async def on_offline(self, conn: RobotConnection) -> int:
        rows = await self.db.fetchall(
            "SELECT task_id FROM tasks WHERE robot_id=? AND status IN "
            "('created','dispatched','running','paused')",
            (conn.robot_id,),
        )
        for row in rows:
            task_id = row["task_id"]
            running_steps = await self.db.fetchall(
                "SELECT step_id FROM task_steps WHERE task_id=? AND status='running'", (task_id,)
            )
            for step in running_steps:
                await self.db.update(
                    "task_steps",
                    {"status": "interrupted", "finished_at": now_ts()},
                    "step_id=?",
                    (step["step_id"],),
                )
            await self.db.update(
                "tasks",
                {"status": "interrupted", "interrupted_at": now_ts()},
                "task_id=?",
                (task_id,),
            )
            conn.runtime.task_event(task_id).set()
            await self._broadcast_task(task_id)
        return len(rows)

    async def on_reconnect(self, conn: RobotConnection) -> list[dict]:
        """重连对账：两步之间中断的任务恢复 running；执行中中断的等待用户确认。"""
        rows = await self.db.fetchall(
            "SELECT task_id FROM tasks WHERE robot_id=? AND status='interrupted'",
            (conn.robot_id,),
        )
        need_confirm: list[dict] = []
        for row in rows:
            task_id = row["task_id"]
            steps = await self.get_steps(task_id)
            if any(step["status"] == "interrupted" for step in steps):
                task = await self.task_public(task_id)
                if task:
                    need_confirm.append(task)
                continue
            await self.db.update(
                "tasks", {"status": "running", "interrupted_at": None}, "task_id=?", (task_id,)
            )
            conn.runtime.active_task_id = task_id
            await self._broadcast_task(task_id)
        return need_confirm

    async def sweep(self) -> None:
        now = now_ts()
        # 云端兜底监控：step 超时后仍在上报 running
        rows = await self.db.fetchall(
            "SELECT s.step_id, s.task_id, s.started_at, s.timeout_ms, t.robot_id "
            "FROM task_steps s JOIN tasks t ON t.task_id = s.task_id "
            "WHERE s.status='running' AND t.status IN ('running','dispatched')"
        )
        for row in rows:
            if row["step_id"] in self._monitored(row["robot_id"]):
                continue
            started = row["started_at"] or now
            deadline = float(started) + float(row["timeout_ms"] or 60000) / 1000.0 + self.settings.step_fallback_grace
            if now <= deadline:
                continue
            self._mark_monitored(row["robot_id"], row["step_id"])
            logger.warning(
                "步骤 %s 超时后 %.0fs 仍无终态，尝试取消任务 %s",
                row["step_id"],
                self.settings.step_fallback_grace,
                row["task_id"],
            )
            await self.connections.broadcast(
                "step_overdue",
                {"task_id": row["task_id"], "step_id": row["step_id"]},
            )
            conn = self.connections.get(row["robot_id"])
            if conn is not None:
                await self.send_control(
                    conn,
                    "cancel",
                    row["task_id"],
                    nlg="动作好像卡住了，我先停下",
                    reason="step_overdue",
                )

        # 中断任务超时 → failed
        rows = await self.db.fetchall(
            "SELECT task_id, interrupted_at FROM tasks WHERE status='interrupted'"
        )
        for row in rows:
            since = row["interrupted_at"] or now
            if now - float(since) > self.settings.interrupted_max_seconds:
                await self._finalize(row["task_id"], "failed", "连接中断后未恢复，任务已失败")

        # 暂停超时 → 取消
        rows = await self.db.fetchall(
            "SELECT task_id, robot_id, paused_at FROM tasks WHERE status='paused'"
        )
        for row in rows:
            since = row["paused_at"] or now
            if now - float(since) <= self.settings.paused_max_seconds:
                continue
            conn = self.connections.get(row["robot_id"])
            if conn is not None:
                await self.send_control(
                    conn, "cancel", row["task_id"], nlg="暂停太久了，我先取消这个任务"
                )
            else:
                await self._finalize(row["task_id"], "cancelled", "暂停超时自动取消")

        # 创建/下发阶段卡死
        rows = await self.db.fetchall(
            "SELECT task_id FROM tasks WHERE status IN ('created','dispatched')"
        )
        for row in rows:
            task = await self.get_task(row["task_id"])
            if task and now - float(task["created_at"]) > 120:
                await self._finalize(row["task_id"], "failed", "任务未能开始执行")

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _monitored(self, robot_id: str) -> set[str]:
        conn = self.connections.get_any(robot_id)
        return conn.runtime.monitored_steps if conn else set()

    def _mark_monitored(self, robot_id: str, step_id: str) -> None:
        conn = self.connections.get_any(robot_id)
        if conn is not None:
            conn.runtime.monitored_steps.add(step_id)

    async def _finalize(
        self, task_id: str, status: str, error: str | None = None
    ) -> None:
        task = await self.get_task(task_id)
        if task is None:
            return
        if task["status"] in TERMINAL:
            return
        updates: dict[str, Any] = {"status": status}
        if status != "interrupted":
            updates["finished_at"] = now_ts()
        if error:
            updates["error"] = error
        await self.db.update("tasks", updates, "task_id=?", (task_id,))

        if status in {"failed", "timeout"}:
            await self.db.execute(
                "UPDATE task_steps SET status='skipped', finished_at=? "
                "WHERE task_id=? AND status IN ('pending','running')",
                (now_ts(), task_id),
            )
        elif status == "cancelled":
            await self.db.execute(
                "UPDATE task_steps SET status='cancelled', finished_at=? "
                "WHERE task_id=? AND status IN ('pending','running','paused','interrupted')",
                (now_ts(), task_id),
            )

        conn = self.connections.get_any(task["robot_id"])
        if conn is not None:
            if conn.runtime.active_task_id == task_id:
                conn.runtime.active_task_id = None
            conn.runtime.task_event(task_id).set()
        await self._broadcast_task(task_id)

    async def _broadcast_task(self, task_id: str) -> None:
        task = await self.task_public(task_id)
        if task is None:
            return
        await self.connections.broadcast("task_update", task)
