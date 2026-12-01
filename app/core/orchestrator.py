"""编排器：一轮用户输入 → 路由 → 有序响应单元 → 对话/任务/控制。"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.agents import create_agent
from app.agents.base import AgentContext, AgentResult, text_result
from app.config import Settings
from app.core.connection import ConnectionManager, RobotConnection
from app.core.router import RouteUnit, Router
from app.core.sessions import SessionService
from app.core.tasks import TaskService
from app.db.database import Database
from app.profiles.manager import ProfileManager
from app.profiles.schema import Profile
from app.protocol.envelope import build_envelope
from app.protocol.errors import ErrorCode
from app.services.commands import TaskDraftResult, build_task_draft
from app.services.llm import LLMClient
from app.services.memory import MemoryService
from app.services.tools import ToolRegistry
from app.utils import digest, is_affirmative, is_negative, json_dumps, new_id, now_ts, parse_number, split_sentences

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        profiles: ProfileManager,
        sessions: SessionService,
        memory: MemoryService,
        tools: ToolRegistry,
        llm: LLMClient,
        tasks: TaskService,
        connections: ConnectionManager,
    ):
        self.settings = settings
        self.db = db
        self.profiles = profiles
        self.sessions = sessions
        self.memory = memory
        self.tools = tools
        self.llm = llm
        self.tasks = tasks
        self.connections = connections
        self.router = Router(settings, llm)

    # ==================================================================
    # 入口
    # ==================================================================
    async def handle_query(
        self, conn: RobotConnection, query: str, request_id: str | None = None
    ) -> None:
        query = (query or "").strip()
        if not query:
            return
        runtime = conn.runtime
        if runtime.active_stream is not None:
            runtime.active_stream["stop"] = True

        session, created = await self.sessions.ensure_session(conn)
        session_id = session["session_id"]
        user_id = conn.user_id
        if created:
            await self.send_greeting(conn, session)

        try:
            if await self._consume_pending(conn, session, query, request_id):
                return
            loaded, _source = self._resolve_profile(conn)
            profile = loaded.profile
            history = await self.sessions.history(session_id, self.settings.short_term_turns)
            memories = await self.memory.recall(user_id, query)
            active_task = await self.tasks.active_task_info(conn.robot_id)
            units = await self.router.route(query, profile, active_task, history)
            if not units:
                units = [RouteUnit(agent=self._fallback_agent(profile), goal=query)]
            await self._run_plan(
                conn,
                session,
                profile,
                units,
                query,
                request_id,
                history,
                memories,
                active_task,
            )
        except Exception:
            logger.exception("处理用户输入失败: %s", digest(query))
            await self._notify_new_turn(
                conn, session, "我这边出了点问题，请再说一次。", agent="system"
            )
        finally:
            await self.memory.after_turn(user_id, session_id)

    async def handle_reconnect(self, conn: RobotConnection) -> None:
        need_confirm = await self.tasks.on_reconnect(conn)
        if not need_confirm:
            return
        session, created = await self.sessions.ensure_session(conn)
        if created:
            return
        task = need_confirm[0]
        await self._set_pending_retry(conn, task)
        notice = conn.profile.persona.notifications.get(
            "interrupted", "刚才连接中断了，要我重新开始吗？"
        )
        await self._notify_new_turn(conn, session, notice, agent="system")

    async def send_greeting(self, conn: RobotConnection, session: dict) -> None:
        greeting = conn.profile.persona.greeting
        if not greeting:
            return
        await self._notify_new_turn(conn, session, greeting, agent="system")

    async def notify_health(self, conn: RobotConnection, text: str) -> None:
        """本体健康告警：以新 turn 主动播报。"""
        if not text:
            return
        session, _ = await self.sessions.ensure_session(conn)
        await self._notify_new_turn(conn, session, text, agent="system")

    # ==================================================================
    # 计划执行
    # ==================================================================
    async def _run_plan(
        self,
        conn: RobotConnection,
        session: dict,
        profile: Profile,
        units: list[RouteUnit],
        query: str,
        request_id: str | None,
        history: list[dict],
        memories: list[dict],
        active_task: dict | None,
    ) -> None:
        multi = len(units) > 1
        plan_id = new_id("plan")
        turns = [conn.runtime.next_turn_id() for _ in units]
        timestamp = now_ts()

        if multi:
            await self.db.insert(
                "response_plans",
                {
                    "plan_id": plan_id,
                    "session_id": session["session_id"],
                    "unit_count": len(units),
                    "status": "running",
                    "created_at": timestamp,
                },
            )
        await self._save_message(
            session_id=session["session_id"],
            role="user",
            content=query,
            turn_id=turns[0],
            plan_id=plan_id,
            unit_seq=1,
            agent=None,
        )
        await self.connections.broadcast(
            "user_message",
            {
                "session_id": session["session_id"],
                "robot_id": conn.robot_id,
                "turn_id": turns[0],
                "content": query,
            },
        )

        plan_failed = False
        for index, unit in enumerate(units):
            if index > 0 and not await self._plan_running(plan_id):
                break
            status = await self._run_unit(
                conn=conn,
                session=session,
                profile=profile,
                unit=unit,
                index=index,
                turn_id=turns[index],
                plan_id=plan_id,
                multi=multi,
                query=query,
                request_id=request_id,
                history=history,
                memories=memories,
                active_task=active_task,
            )
            if status == "task_failed":
                plan_failed = True
                break
            if status == "stop_plan":
                break

        if multi:
            row = await self.db.fetchone(
                "SELECT status FROM response_plans WHERE plan_id=?", (plan_id,)
            )
            if row and row["status"] == "running":
                await self.db.update(
                    "response_plans",
                    {"status": "failed" if plan_failed else "success", "finished_at": now_ts()},
                    "plan_id=?",
                    (plan_id,),
                )

    async def _run_unit(
        self,
        *,
        conn: RobotConnection,
        session: dict,
        profile: Profile,
        unit: RouteUnit,
        index: int,
        turn_id: str,
        plan_id: str,
        multi: bool,
        query: str,
        request_id: str | None,
        history: list[dict],
        memories: list[dict],
        active_task: dict | None,
    ) -> str:
        session_id = session["session_id"]
        out_plan = plan_id if multi else None
        out_seq = index + 1 if multi else None
        agent_name = unit.agent

        try:
            if unit.forced:
                kind = unit.forced.get("kind")
                if kind == "chat":
                    result = text_result(str(unit.forced.get("text") or ""))
                    agent_name = unit.agent
                elif kind == "control":
                    return await self._handle_control(
                        conn,
                        session,
                        profile,
                        agent_name,
                        unit.forced.get("action"),
                        unit.forced.get("nlg", ""),
                        turn_id,
                        out_plan,
                        out_seq,
                    )
                else:
                    draft = build_task_draft(
                        profile, unit.agent, unit.forced.get("raw_draft") or {}, query
                    )
                    return await self._handle_task(
                        conn, session, profile, agent_name, draft, turn_id, plan_id,
                        out_plan, out_seq, "safety", request_id, query,
                    )
            else:
                agent_def = profile.agent_by_name(unit.agent) or profile.chat_agent()
                if agent_def is None:
                    logger.error("profile 缺少可用 Agent，无法处理: %s", unit.agent)
                    return "ok"
                agent_name = agent_def.name
                context = AgentContext(
                    robot_id=conn.robot_id,
                    user_id=conn.user_id,
                    session_id=session_id,
                    robot_type=conn.robot_type,
                    query=query,
                    goal=unit.goal,
                    plan_id=plan_id,
                    unit_seq=index + 1,
                    profile=profile,
                    agent_def=agent_def,
                    history=history,
                    memories=memories,
                    robot_state=conn.runtime.last_state,
                    robot_health=conn.runtime.health,
                    active_task=active_task,
                    llm=self.llm,
                    memory=self.memory,
                    tools=self.tools,
                    settings=self.settings,
                )
                started = time.perf_counter()
                status = "ok"
                error: str | None = None
                try:
                    result = await asyncio.wait_for(
                        create_agent(agent_def).handle(context),
                        timeout=self.settings.agent_timeout,
                    )
                except asyncio.TimeoutError:
                    status = "timeout"
                    error = "Agent 超时"
                    result = text_result("我这边反应有点慢，请再说一次。")
                except Exception as exc:
                    status = "error"
                    error = str(exc)
                    logger.exception("Agent %s 执行失败", agent_name)
                    result = text_result(profile.persona.fallback or "我这边出了点问题。")
                await self._record_agent_run(
                    conn,
                    session_id,
                    turn_id,
                    plan_id,
                    index + 1,
                    agent_name,
                    digest(query),
                    result.kind if result else "chat",
                    int((time.perf_counter() - started) * 1000),
                    status,
                    error,
                )

        except Exception:
            logger.exception("响应单元执行失败")
            result = text_result("我这边出了点问题，请再说一次。")

        if result.kind == "task":
            draft = build_task_draft(profile, agent_name, result.task_draft or {}, query)
            return await self._handle_task(
                conn, session, profile, agent_name, draft, turn_id, plan_id,
                out_plan, out_seq, agent_name, request_id, query,
            )
        if result.kind == "control":
            control = result.control or {}
            return await self._handle_control(
                conn,
                session,
                profile,
                agent_name,
                control.get("action"),
                control.get("nlg", ""),
                turn_id,
                out_plan,
                out_seq,
            )
        await self._emit_chat(
            conn,
            session,
            turn_id,
            out_plan,
            out_seq,
            agent_name,
            result,
            request_id=request_id,
        )
        return "ok"

    # ==================================================================
    # 对话输出
    # ==================================================================
    async def _emit_chat(
        self,
        conn: RobotConnection,
        session: dict,
        turn_id: str,
        plan_id: str | None,
        unit_seq: int | None,
        agent_name: str,
        result: AgentResult,
        request_id: str | None = None,
    ) -> str:
        # 同一机器人同一时刻只播报一路 chat 流，避免多路流交织
        async with conn.runtime.output_lock:
            return await self._emit_chat_locked(
                conn, session, turn_id, plan_id, unit_seq, agent_name, result, request_id
            )

    async def _emit_chat_locked(
        self,
        conn: RobotConnection,
        session: dict,
        turn_id: str,
        plan_id: str | None,
        unit_seq: int | None,
        agent_name: str,
        result: AgentResult,
        request_id: str | None,
    ) -> str:
        message_id = new_id("msg")
        runtime = conn.runtime
        stream_state = {"message_id": message_id, "turn_id": turn_id, "stop": False}
        runtime.active_stream = stream_state
        collected: list[str] = []
        seq = 0
        interrupted = False

        async def _send_delta(chunk: str) -> None:
            nonlocal seq
            seq += 1
            await conn.send(
                build_envelope(
                    "chat",
                    "chat_delta",
                    {"message_id": message_id, "seq": seq, "delta": chunk},
                    turn_id=turn_id,
                    plan_id=plan_id,
                    unit_seq=unit_seq,
                )
            )
            await self.connections.broadcast(
                "chat_delta",
                {
                    "robot_id": conn.robot_id,
                    "session_id": session["session_id"],
                    "message_id": message_id,
                    "turn_id": turn_id,
                    "seq": seq,
                    "delta": chunk,
                },
            )

        try:
            if result.text_stream is not None:
                async for chunk in result.text_stream:
                    if stream_state["stop"]:
                        interrupted = True
                        break
                    if not chunk:
                        continue
                    collected.append(chunk)
                    await _send_delta(chunk)
            else:
                text = result.text or ""
                for chunk in split_sentences(text, 20):
                    if stream_state["stop"]:
                        interrupted = True
                        break
                    collected.append(chunk)
                    await _send_delta(chunk)
        finally:
            if runtime.active_stream is stream_state:
                runtime.active_stream = None

        content = "".join(collected)
        end_payload: dict[str, Any] = {
            "message_id": message_id,
            "content": content,
            "sources": result.sources or [],
        }
        if interrupted:
            end_payload["interrupted"] = True
        await conn.send(
            build_envelope(
                "chat",
                "chat_end",
                end_payload,
                turn_id=turn_id,
                plan_id=plan_id,
                unit_seq=unit_seq,
                request_id=request_id,
            )
        )
        await self.connections.broadcast(
            "chat_end",
            {
                "robot_id": conn.robot_id,
                "session_id": session["session_id"],
                "message_id": message_id,
                "turn_id": turn_id,
                "content": content,
                "sources": result.sources or [],
                "interrupted": interrupted,
            },
        )
        if content:
            await self._save_message(
                session_id=session["session_id"],
                role="assistant",
                content=content,
                turn_id=turn_id,
                plan_id=plan_id,
                unit_seq=unit_seq,
                agent=agent_name,
                sources=result.sources or None,
            )
        return content

    async def _notify_new_turn(
        self, conn: RobotConnection, session: dict, text: str, agent: str = "system"
    ) -> None:
        if not text:
            return
        turn_id = conn.runtime.next_turn_id()
        await self._emit_chat(
            conn, session, turn_id, None, None, agent, text_result(text)
        )

    async def _task_notice(
        self,
        profile: Profile,
        draft: TaskDraftResult,
        task: dict,
        query: str,
        status: str,
        reason: str | None = None,
    ) -> str:
        if status == "success":
            fallback = profile.persona.notifications.get("task_done", "好了，动作已完成")
            purpose = "task_notice_success"
            instruction = (
                "任务刚刚执行完成，请用一句自然口语向用户播报，像日常说话，不要像系统提示。"
                "结合用户指令和实际动作，不要复述具体数字参数，不要编造未执行的动作。"
            )
        elif status in {"failed", "timeout"}:
            fallback = profile.persona.notifications.get("task_failed", "这一步没成功，要我重试吗？")
            if reason:
                fallback = f"{fallback}（{reason}）"
            purpose = "task_notice_failed"
            instruction = (
                "任务执行失败了，请用一句自然口语告诉用户没成功，并询问是否重试。"
                "可以自然带出失败原因，但不要编造原因，不要指责用户，不要复述具体数字参数。"
            )
        else:
            fallback = profile.persona.notifications.get(
                "interrupted", "刚才连接中断了，要我重新开始吗？"
            )
            purpose = "task_notice_interrupted"
            instruction = (
                "任务因为连接中断没有做完，请用一句自然口语告知用户，并询问是否重新开始。"
                "不要编造中断原因，不要复述具体数字参数。"
            )
        if (self.settings.task_notice_mode or "template").lower() != "llm":
            return fallback

        actions = [
            step.get("nlg") or step.get("intent")
            for step in draft.steps
            if step.get("nlg") or step.get("intent")
        ]
        steps = task.get("steps") or []
        done = sum(1 for step in steps if step.get("status") == "success")
        total = len(steps) or len(draft.steps)
        created = float(task.get("created_at") or now_ts())
        finished = float(task.get("finished_at") or now_ts())
        elapsed = max(0.0, finished - created)
        if status == "success":
            result_line = f"结果：成功，共{total}步，耗时{elapsed:.1f}秒"
        elif status in {"failed", "timeout"}:
            label = "超时" if status == "timeout" else "失败"
            result_line = f"结果：{label}"
            if reason:
                result_line += f"（原因：{reason}）"
            result_line += f"，已完成 {done}/{total} 步"
        else:
            result_line = f"结果：执行中断，已完成 {done}/{total} 步"

        messages = [
            {
                "role": "system",
                "content": (
                    f"你是机器人「{profile.persona.name}」。{instruction}"
                    "不要加引号或“播报：”前缀，不超过30个字。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户指令：{query}\n"
                    f"实际执行：{'、'.join(actions) or '任务'}\n"
                    f"{result_line}"
                ),
            },
        ]
        try:
            result = await self.llm.chat(messages, meta={"purpose": purpose})
        except Exception as exc:
            logger.warning("任务播报生成失败，回退模板: %s", exc)
            return fallback
        text = (result.content or "").strip().strip("「」\"'“”")
        return text[:60] or fallback

    async def _save_task_tool_call(
        self,
        conn: RobotConnection,
        session: dict,
        agent_name: str,
        draft: TaskDraftResult,
        turn_id: str,
        plan_id: str | None,
        unit_seq: int | None,
    ) -> str:
        call_id = new_id("call")
        arguments = {"mode": draft.mode, "steps": draft.steps}
        await self._save_message(
            session_id=session["session_id"],
            role="assistant",
            content="",
            turn_id=turn_id,
            plan_id=plan_id,
            unit_seq=unit_seq,
            agent=agent_name,
            source="tool_call",
            tool_name="ROBOT_CONTROL",
            tool_calls=[
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "ROBOT_CONTROL",
                        "arguments": json_dumps(arguments),
                    },
                }
            ],
        )
        await self.connections.broadcast(
            "tool_call",
            {
                "robot_id": conn.robot_id,
                "session_id": session["session_id"],
                "turn_id": turn_id,
                "call_id": call_id,
                "name": "ROBOT_CONTROL",
                "arguments": arguments,
            },
        )
        return call_id

    async def _save_task_tool_result(
        self,
        conn: RobotConnection,
        session: dict,
        call_id: str,
        result: Any,
        turn_id: str,
        plan_id: str | None,
        unit_seq: int | None,
    ) -> None:
        accepted = getattr(result, "task_id", None) is not None
        body = {
            "accepted": accepted,
            "task_id": getattr(result, "task_id", None),
            "message": "本体已接受任务" if accepted else (getattr(result, "error", None) or "任务下发失败"),
        }
        await self._save_message(
            session_id=session["session_id"],
            role="tool",
            content=json_dumps(body),
            turn_id=turn_id,
            plan_id=plan_id,
            unit_seq=unit_seq,
            agent=None,
            task_id=body["task_id"],
            source="tool_result",
            tool_call_id=call_id,
            tool_name="ROBOT_CONTROL",
        )
        await self.connections.broadcast(
            "tool_result",
            {
                "robot_id": conn.robot_id,
                "session_id": session["session_id"],
                "turn_id": turn_id,
                **body,
            },
        )

    async def _save_robot_event(
        self, conn: RobotConnection, session: dict, task: dict
    ) -> str:
        status = task.get("status")
        labels = {
            "success": "成功",
            "failed": "失败",
            "timeout": "超时",
            "interrupted": "中断",
            "cancelled": "已取消",
        }
        content = f"【ROBOT_EVENT】: 任务 {task.get('task_id')} {labels.get(status, status)}"
        if task.get("error"):
            content += f"（{task['error']}）"
        steps = task.get("steps") or []
        if status != "success" and steps:
            done = sum(1 for step in steps if step.get("status") == "success")
            content += f"，已完成 {done}/{len(steps)} 步"
        turn_id = conn.runtime.next_turn_id()
        await self._save_message(
            session_id=session["session_id"],
            role="user",
            content=content,
            turn_id=turn_id,
            plan_id=None,
            unit_seq=None,
            agent="robot",
            task_id=task.get("task_id"),
            source="robot_event",
        )
        await self.connections.broadcast(
            "robot_event",
            {
                "robot_id": conn.robot_id,
                "session_id": session["session_id"],
                "turn_id": turn_id,
                "task_id": task.get("task_id"),
                "status": status,
                "content": content,
            },
        )
        return turn_id

    async def _finish_task_unit(
        self,
        conn: RobotConnection,
        session: dict,
        profile: Profile,
        draft: TaskDraftResult,
        task: dict | None,
        query: str,
        agent_name: str,
    ) -> str:
        status = (task or {}).get("status")
        if status == "cancelled":
            return "stop_plan"
        if status not in {"success", "failed", "timeout", "interrupted"}:
            return "ok"
        if not task.get("steps") and task.get("task_id"):
            public = await self.tasks.task_public(task["task_id"])
            if public is not None:
                task = public
        await self._save_robot_event(conn, session, task)
        if status == "success":
            notice = await self._task_notice(profile, draft, task, query, status)
            await self._notify_new_turn(conn, session, notice, agent=agent_name)
            return "ok"
        await self._set_pending_retry(conn, task)
        reason = None
        if status == "timeout":
            reason = "执行超时"
        elif status == "failed":
            reason = task.get("error") or "执行失败"
        notice = await self._task_notice(profile, draft, task, query, status, reason)
        await self._notify_new_turn(conn, session, notice, agent="system")
        return "task_failed" if status in {"failed", "timeout"} else "stop_plan"

    # ==================================================================
    # 任务
    # ==================================================================
    async def _handle_task(
        self,
        conn: RobotConnection,
        session: dict,
        profile: Profile,
        agent_name: str,
        draft: TaskDraftResult,
        turn_id: str,
        plan_id: str,
        out_plan: str | None,
        out_seq: int | None,
        run_agent: str,
        request_id: str | None,
        query: str,
    ) -> str:
        if not draft.ok:
            if draft.error_kind == "clarify" and draft.pending:
                conn.runtime.pending = {
                    "kind": "command",
                    "payload": {**draft.pending, "agent": agent_name},
                    "created_at": now_ts(),
                    "expires_at": now_ts() + self.settings.pending_ttl,
                    "turns": 0,
                }
            await self._emit_chat(
                conn,
                session,
                turn_id,
                out_plan,
                out_seq,
                agent_name,
                text_result(draft.message or "这个我暂时做不到。"),
                request_id=request_id,
            )
            return "ok"

        async with conn.runtime.dispatch_lock:
            previous_plan = conn.runtime.current_plan
            if previous_plan and previous_plan != plan_id:
                await self._cancel_plan(previous_plan)
            active = await self.tasks.active_task_info(conn.robot_id)
            if active is not None:
                cancelled = await self.tasks.send_control(
                    conn,
                    "cancel",
                    active["task_id"],
                    nlg="好的，我先停下当前动作",
                    turn_id=turn_id,
                )
                if not cancelled:
                    await conn.send_error(
                        ErrorCode.TASK_CONFLICT, "上一任务取消未确认，请稍后再试"
                    )
                    await self._emit_chat(
                        conn,
                        session,
                        turn_id,
                        out_plan,
                        out_seq,
                        agent_name,
                        text_result("上一个动作还没停下，请稍等一下再说。"),
                        request_id=request_id,
                    )
                    return "stop_plan"
            conn.runtime.current_plan = plan_id
            call_id = await self._save_task_tool_call(
                conn, session, agent_name, draft, turn_id, out_plan, out_seq
            )
            result = await self.tasks.dispatch(
                conn, draft, turn_id, out_plan, out_seq or 1, agent_name
            )
            await self._save_task_tool_result(
                conn, session, call_id, result, turn_id, out_plan, out_seq
            )

        if result.task_id is None:
            await self._notify_new_turn(
                conn,
                session,
                f"任务没能下发：{result.error or '未知错误'}。",
                agent="system",
            )
            return "task_failed"

        timeout = sum(int(step.get("timeout_ms") or 60000) for step in draft.steps) / 1000.0 + 180
        task = await self.tasks.wait_terminal(conn.robot_id, result.task_id, timeout)
        return await self._finish_task_unit(
            conn, session, profile, draft, task, query, run_agent
        )

    async def _handle_control(
        self,
        conn: RobotConnection,
        session: dict,
        profile: Profile,
        agent_name: str,
        action: str | None,
        nlg: str,
        turn_id: str,
        out_plan: str | None,
        out_seq: int | None,
    ) -> str:
        if action not in {"pause", "resume", "cancel"}:
            await self._emit_chat(
                conn,
                session,
                turn_id,
                out_plan,
                out_seq,
                agent_name,
                text_result("我没听清要做什么。"),
            )
            return "ok"
        active = await self.tasks.active_task_info(conn.robot_id)
        if active is None:
            await self._emit_chat(
                conn,
                session,
                turn_id,
                out_plan,
                out_seq,
                agent_name,
                text_result("现在没有正在执行的任务。"),
            )
            return "ok"
        async with conn.runtime.dispatch_lock:
            ok = await self.tasks.send_control(
                conn, action, active["task_id"], nlg=nlg, turn_id=turn_id
            )
        if not ok:
            await self._emit_chat(
                conn,
                session,
                turn_id,
                out_plan,
                out_seq,
                agent_name,
                text_result("操作没有成功，请稍后再试。"),
            )
            return "ok"
        await self._save_message(
            session_id=session["session_id"],
            role="assistant",
            content=nlg or f"已执行 {action}",
            turn_id=turn_id,
            plan_id=out_plan,
            unit_seq=out_seq,
            agent=agent_name,
        )
        return "ok"

    # ==================================================================
    # 待补全 / 重试确认
    # ==================================================================
    async def _consume_pending(
        self,
        conn: RobotConnection,
        session: dict,
        query: str,
        request_id: str | None,
    ) -> bool:
        pending = conn.runtime.pending
        if not pending:
            return False
        pending["turns"] = int(pending.get("turns") or 0) + 1
        if (
            now_ts() > float(pending.get("expires_at") or 0)
            or pending["turns"] > self.settings.pending_turns
        ):
            conn.runtime.pending = None
            return False
        kind = pending.get("kind")
        if kind == "retry":
            return await self._consume_retry(conn, session, pending, query, request_id)
        if kind == "command":
            return await self._consume_command(conn, session, pending, query, request_id)
        conn.runtime.pending = None
        return False

    async def _consume_retry(
        self,
        conn: RobotConnection,
        session: dict,
        pending: dict,
        query: str,
        request_id: str | None,
    ) -> bool:
        payload = pending.get("payload") or {}
        if is_affirmative(query):
            conn.runtime.pending = None
            turn_id = conn.runtime.next_turn_id()
            await self._save_message(
                session_id=session["session_id"],
                role="user",
                content=query,
                turn_id=turn_id,
                plan_id=None,
                unit_seq=None,
                agent=None,
            )
            loaded, _ = self._resolve_profile(conn)
            draft = build_task_draft(
                loaded.profile,
                payload.get("agent") or self._fallback_agent(loaded.profile),
                payload.get("raw_draft") or {},
                query,
            )
            if not draft.ok:
                await self._notify_new_turn(
                    conn, session, draft.message or "重来失败，请重新告诉我动作。", agent="system"
                )
                return True
            agent_name = payload.get("agent") or "control"
            call_id = await self._save_task_tool_call(
                conn, session, agent_name, draft, turn_id, None, 1
            )
            result = await self.tasks.dispatch(conn, draft, turn_id, None, 1, agent_name)
            await self._save_task_tool_result(
                conn, session, call_id, result, turn_id, None, 1
            )
            if result.task_id is None:
                await self._notify_new_turn(
                    conn, session, f"任务没能下发：{result.error}。", agent="system"
                )
                return True
            timeout = (
                sum(int(step.get("timeout_ms") or 60000) for step in draft.steps) / 1000.0 + 180
            )
            task = await self.tasks.wait_terminal(conn.robot_id, result.task_id, timeout)
            await self._finish_task_unit(
                conn, session, loaded.profile, draft, task, query, agent_name
            )
            return True
        if is_negative(query):
            conn.runtime.pending = None
            await self._notify_new_turn(conn, session, "好的，那就不重来了。", agent="system")
            return True
        conn.runtime.pending = None
        return False

    async def _consume_command(
        self,
        conn: RobotConnection,
        session: dict,
        pending: dict,
        query: str,
        request_id: str | None,
    ) -> bool:
        payload = pending.get("payload") or {}
        missing = payload.get("missing") or []
        if not missing:
            conn.runtime.pending = None
            return False
        # 用户改说其他意图时放弃待补全，走正常路由
        if any(
            hint in query
            for hint in (
                "天气",
                "新闻",
                "股票",
                "记住",
                "忘掉",
                "记忆",
                "在做什么",
                "还剩",
                "进度",
                "暂停",
                "取消",
                "播放",
                "导航",
            )
        ):
            conn.runtime.pending = None
            return False
        loaded, _ = self._resolve_profile(conn)
        profile = loaded.profile
        agent_name = payload.get("agent") or self._fallback_agent(profile)
        domain = payload.get("domain")
        intent = payload.get("intent")
        intent_def = profile.find_intent_in_agent(agent_name, domain, intent)
        if intent_def is None:
            conn.runtime.pending = None
            return False
        slot_name = missing[0]
        slot_def = intent_def.slot_map().get(slot_name)
        raw_steps = payload.get("steps") or []
        if not raw_steps:
            conn.runtime.pending = None
            return False
        step = raw_steps[0]
        slots = dict(step.get("slots") or {})
        if slot_def and slot_def.type == "number":
            number = parse_number(query)
            if number is None:
                await self._emit_chat(
                    conn,
                    session,
                    conn.runtime.next_turn_id(),
                    None,
                    None,
                    agent_name,
                    text_result(f"请告诉我{slot_def.name}的数值。"),
                    request_id=request_id,
                )
                return True
            slots[slot_name] = number
        else:
            slots[slot_name] = query.strip()
        step["slots"] = slots
        candidate = {"mode": payload.get("mode") or "serial", "steps": [step]}
        draft = build_task_draft(profile, agent_name, candidate, query)
        if not draft.ok:
            if draft.error_kind == "clarify" and draft.pending:
                payload.update(draft.pending)
                payload["agent"] = agent_name
                pending["payload"] = payload
                pending["expires_at"] = now_ts() + self.settings.pending_ttl
                pending["turns"] = 0
                conn.runtime.pending = pending
            await self._emit_chat(
                conn,
                session,
                conn.runtime.next_turn_id(),
                None,
                None,
                agent_name,
                text_result(draft.message or "还差一些信息。"),
                request_id=request_id,
            )
            return True
        conn.runtime.pending = None
        turn_id = conn.runtime.next_turn_id()
        await self._save_message(
            session_id=session["session_id"],
            role="user",
            content=query,
            turn_id=turn_id,
            plan_id=None,
            unit_seq=None,
            agent=None,
        )
        call_id = await self._save_task_tool_call(
            conn, session, agent_name, draft, turn_id, None, 1
        )
        result = await self.tasks.dispatch(conn, draft, turn_id, None, 1, agent_name)
        await self._save_task_tool_result(conn, session, call_id, result, turn_id, None, 1)
        if result.task_id is None:
            await self._notify_new_turn(
                conn, session, f"任务没能下发：{result.error}。", agent="system"
            )
            return True
        timeout = sum(int(step.get("timeout_ms") or 60000) for step in draft.steps) / 1000.0 + 180
        task = await self.tasks.wait_terminal(conn.robot_id, result.task_id, timeout)
        await self._finish_task_unit(conn, session, profile, draft, task, query, agent_name)
        return True

    async def _set_pending_retry(self, conn: RobotConnection, task: dict) -> None:
        steps = task.get("steps") or []
        remaining = [
            {
                "domain": step["domain"],
                "intent": step["intent"],
                "slots": {
                    key: value
                    for key, value in (step.get("slots") or {}).items()
                    if key != "nlg"
                },
            }
            for step in steps
            if step.get("status") in {"pending", "interrupted", "failed", "timeout", "skipped"}
        ]
        if not remaining:
            return
        conn.runtime.pending = {
            "kind": "retry",
            "payload": {
                "task_id": task.get("task_id"),
                "agent": task.get("agent") or "control",
                "raw_draft": {"mode": "serial", "steps": remaining},
            },
            "created_at": now_ts(),
            "expires_at": now_ts() + self.settings.pending_ttl,
            "turns": 0,
        }

    # ==================================================================
    # 工具方法
    # ==================================================================
    def _resolve_profile(self, conn: RobotConnection):
        try:
            return self.profiles.get(conn.robot_type)
        except Exception as exc:
            logger.warning("获取 profile 失败，使用连接快照: %s", exc)
            return conn.loaded, conn.profile_source

    def _fallback_agent(self, profile: Profile) -> str:
        agent = profile.chat_agent()
        return agent.name if agent else "chat"

    async def _plan_running(self, plan_id: str) -> bool:
        row = await self.db.fetchone(
            "SELECT status FROM response_plans WHERE plan_id=?", (plan_id,)
        )
        return row is None or row["status"] == "running"

    async def _cancel_plan(self, plan_id: str) -> None:
        await self.db.update(
            "response_plans",
            {"status": "cancelled", "finished_at": now_ts()},
            "plan_id=? AND status='running'",
            (plan_id,),
        )

    async def _save_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        turn_id: str | None,
        plan_id: str | None,
        unit_seq: int | None,
        agent: str | None,
        task_id: str | None = None,
        sources: list[dict] | None = None,
        source: str = "chat",
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
    ) -> None:
        await self.db.insert(
            "messages",
            {
                "message_id": new_id("msg"),
                "session_id": session_id,
                "turn_id": turn_id,
                "plan_id": plan_id,
                "unit_seq": unit_seq,
                "agent": agent,
                "role": role,
                "content": content,
                "task_id": task_id,
                "sources": json_dumps(sources) if sources else None,
                "source": source,
                "tool_calls": json_dumps(tool_calls) if tool_calls else None,
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "created_at": now_ts(),
            },
        )
        await self.sessions.touch(session_id)

    async def _record_agent_run(
        self,
        conn: RobotConnection,
        session_id: str,
        turn_id: str,
        plan_id: str,
        unit_seq: int,
        agent: str,
        input_digest: str,
        output_kind: str,
        latency_ms: int,
        status: str,
        error: str | None,
    ) -> None:
        run_id = new_id("run")
        record = {
            "run_id": run_id,
            "trace_id": turn_id,
            "session_id": session_id,
            "plan_id": plan_id,
            "unit_seq": unit_seq,
            "agent": agent,
            "input_digest": input_digest,
            "output_kind": output_kind,
            "latency_ms": latency_ms,
            "status": status,
            "error": error,
            "created_at": now_ts(),
        }
        await self.db.insert("agent_runs", record)
        conn.runtime.push_agent_run(record)
        await self.connections.broadcast("agent_run", record)
