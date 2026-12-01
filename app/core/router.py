"""Router：安全前置规则 + LLM 语义路由。"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.profiles.schema import Profile, parse_emergency_intent
from app.services.llm import LLMClient
from app.utils import strip_punctuation

logger = logging.getLogger(__name__)

_STOP_WORDS = {"停下", "停", "停下来", "停止", "急停", "别动", "停止动作", "快停下"}
_CANCEL_WORDS = {"取消", "取消任务", "取消当前任务"}
_PAUSE_WORDS = {"暂停", "暂停任务", "暂停一下"}
_RESUME_WORDS = {"继续", "继续任务", "继续刚才的"}


@dataclass
class RouteUnit:
    agent: str
    goal: str
    forced: dict[str, Any] | None = None


class Router:
    def __init__(self, settings: Settings, llm: LLMClient):
        self.settings = settings
        self.llm = llm

    async def route(
        self,
        query: str,
        profile: Profile,
        active_task: dict | None,
        history: list[dict],
    ) -> list[RouteUnit]:
        safety = self._safety_route(query, profile, active_task)
        if safety is not None:
            return safety
        return await self._llm_route(query, profile, active_task, history)

    # ------------------------------------------------------------------
    # 安全确定性路由
    # ------------------------------------------------------------------
    def _safety_route(
        self, query: str, profile: Profile, active_task: dict | None
    ) -> list[RouteUnit] | None:
        cleaned = strip_punctuation(query)
        if not cleaned:
            return None
        is_stop = cleaned in _STOP_WORDS or cleaned.startswith("急停")
        is_cancel = cleaned in _CANCEL_WORDS
        is_pause = cleaned in _PAUSE_WORDS
        is_resume = cleaned in _RESUME_WORDS
        if not (is_stop or is_cancel or is_pause or is_resume):
            return None

        task_agent = self._agent_of_type(profile, "taskctl")
        chat_agent = profile.chat_agent()

        if active_task is not None:
            if is_stop or is_cancel:
                if task_agent is not None:
                    return [
                        RouteUnit(
                            agent=task_agent.name,
                            goal="取消当前任务",
                            forced={"kind": "control", "action": "cancel", "nlg": "好的，这就停下"},
                        )
                    ]
                return [RouteUnit(agent=chat_agent.name, goal=query)] if chat_agent else []
            if is_pause or is_resume:
                if task_agent is not None:
                    action = "pause" if is_pause else "resume"
                    nlg = "好的，这就暂停" if is_pause else "好的，继续执行"
                    return [
                        RouteUnit(
                            agent=task_agent.name,
                            goal="暂停任务" if is_pause else "继续任务",
                            forced={"kind": "control", "action": action, "nlg": nlg},
                        )
                    ]

        if is_stop:
            emergency = parse_emergency_intent(profile.safety.emergency_stop_intent)
            if emergency is not None:
                domain, intent = emergency
                found = profile.find_intent(domain, intent)
                if found is not None:
                    agent_name, _ = found
                    return [
                        RouteUnit(
                            agent=agent_name,
                            goal="停止动作",
                            forced={
                                "kind": "task",
                                "raw_draft": {
                                    "mode": "serial",
                                    "steps": [{"domain": domain, "intent": intent, "slots": {}}],
                                },
                            },
                        )
                    ]
            text = "现在没有正在执行的任务，你是想让我停止动作吗？"
            return [RouteUnit(agent=chat_agent.name, goal=query, forced={"kind": "chat", "text": text})] if chat_agent else []

        if is_cancel:
            text = "现在没有正在执行的任务，要取消什么？"
            return [RouteUnit(agent=chat_agent.name, goal=query, forced={"kind": "chat", "text": text})] if chat_agent else []

        if is_pause or is_resume:
            text = "现在没有正在执行的任务。"
            return [RouteUnit(agent=chat_agent.name, goal=query, forced={"kind": "chat", "text": text})] if chat_agent else []

        return None

    @staticmethod
    def _agent_of_type(profile: Profile, type_name: str):
        for agent in profile.enabled_agents():
            if agent.type == type_name:
                return agent
        return None

    # ------------------------------------------------------------------
    # LLM 语义路由
    # ------------------------------------------------------------------
    async def _llm_route(
        self,
        query: str,
        profile: Profile,
        active_task: dict | None,
        history: list[dict],
    ) -> list[RouteUnit]:
        chat_agent = profile.chat_agent()
        fallback_name = chat_agent.name if chat_agent else "chat"
        agents_payload = []
        for agent in profile.enabled_agents():
            agents_payload.append(
                {
                    "name": agent.name,
                    "type": agent.type,
                    "description": agent.description,
                    "tools": agent.tools,
                    "capabilities": [
                        {
                            "domain": domain.domain,
                            "intent": intent.intent,
                            "description": intent.description,
                        }
                        for domain in agent.capabilities
                        for intent in domain.intents
                    ],
                }
            )
        system = (
            "你是机器人云端大脑的路由器。根据用户输入与当前任务状态，选择需要调用的子 Agent，"
            "并按用户语意顺序输出调用计划。只输出 JSON："
            '{"units":[{"agent":"agent 名称","goal":"一句话目标"}]}。'
            f"最多 {self.settings.plan_max_units} 个单元；无法归类时选择 chat Agent；"
            "闲聊、知识问答、工具查询只调用对应 chat/tool Agent；只有明确可执行动作才调用 task 类型 Agent；"
            "任务进度查询与任务控制调用 taskctl Agent；记忆管理调用 memory Agent。"
            "同一个 Agent 最多出现一次：一句话里的多个同类动作（例如“前进并左转”）必须合并为一个单元，"
            "交给该 Agent 一次性拆解为多个 step；不要把每个动作拆成独立单元。"
            "每个单元的 goal 只写该 Agent 负责的那部分内容，不要把其他 Agent 的内容混进去；"
            "例如“前进两米再查天气”应拆成 control 的“前进两米”和 weather 的“查天气”。"
            f"\n可用 Agent：{json.dumps(agents_payload, ensure_ascii=False)}"
        )
        active_summary = None
        if active_task:
            active_summary = {
                "task_id": active_task.get("task_id"),
                "status": active_task.get("status"),
                "done_steps": active_task.get("done_steps"),
                "total_steps": active_task.get("total_steps"),
            }
        messages = [
            {"role": "system", "content": system},
            *[
                {"role": item["role"], "content": item["content"]}
                for item in history[-6:]
                if item.get("role") in {"user", "assistant"}
            ],
            {
                "role": "user",
                "content": f"当前任务：{json.dumps(active_summary, ensure_ascii=False)}\n用户输入：{query}",
            },
        ]
        try:
            raw = await self.llm.chat_json(
                messages,
                purpose="router",
                meta={
                    "agents": agents_payload,
                    "query": query,
                    "active_task": active_summary,
                },
            )
        except Exception as exc:
            logger.warning("路由调用失败，兜底 chat: %s", exc)
            return [RouteUnit(agent=fallback_name, goal=query)]

        units_raw = raw.get("units") if isinstance(raw, dict) else None
        if not isinstance(units_raw, list) or not units_raw:
            return [RouteUnit(agent=fallback_name, goal=query)]

        units: list[RouteUnit] = []
        seen_agents: set[str] = set()
        for item in units_raw[: self.settings.plan_max_units]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("agent") or "").strip()
            agent = profile.agent_by_name(name)
            if agent is None:
                logger.warning("路由返回了未启用的 Agent: %s，降级 chat", name)
                continue
            goal = str(item.get("goal") or query)
            if name in seen_agents:
                # 同一 Agent 只执行一次，避免重复拆解同一句输入
                for existing in units:
                    if existing.agent == name:
                        existing.goal = f"{existing.goal}；{goal}"
                        break
                continue
            seen_agents.add(name)
            units.append(RouteUnit(agent=name, goal=goal))
        if not units:
            units = [RouteUnit(agent=fallback_name, goal=query)]
        return units
