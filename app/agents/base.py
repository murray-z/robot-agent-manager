"""Agent 统一接口与上下文/结果模型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from app.config import Settings
from app.profiles.schema import AgentDef, Profile
from app.services.llm import LLMClient
from app.services.memory import MemoryService
from app.services.tools import ToolRegistry


@dataclass
class AgentContext:
    """一次 Agent 调用所需的全部上下文。"""

    robot_id: str
    user_id: str
    session_id: str
    robot_type: str
    query: str
    goal: str
    plan_id: str
    unit_seq: int
    profile: Profile
    agent_def: AgentDef
    history: list[dict] = field(default_factory=list)
    memories: list[dict] = field(default_factory=list)
    robot_state: dict = field(default_factory=dict)
    robot_health: dict = field(default_factory=dict)
    active_task: dict | None = None
    llm: LLMClient | None = None
    memory: MemoryService | None = None
    tools: ToolRegistry | None = None
    settings: Settings | None = None

    @property
    def persona(self):
        return self.profile.persona


@dataclass
class AgentResult:
    kind: str  # chat / task / control
    text_stream: AsyncIterator[str] | None = None
    text: str | None = None
    task_draft: dict | None = None
    control: dict | None = None
    sources: list[dict] = field(default_factory=list)
    delegate_to: str | None = None
    error: str | None = None


async def stream_text(text: str) -> AsyncIterator[str]:
    yield text


def text_result(text: str, sources: list[dict] | None = None) -> AgentResult:
    return AgentResult(kind="chat", text=text, sources=sources or [])


class BaseAgent:
    """所有内置 Agent 的基类：无状态，按需实例化。"""

    type: str = ""
    label: str = ""

    async def handle(self, ctx: AgentContext) -> AgentResult:  # pragma: no cover - 接口
        raise NotImplementedError


class Agent(Protocol):
    name: str
    type: str

    async def handle(self, ctx: AgentContext) -> AgentResult: ...


def build_system_prompt(ctx: AgentContext, extra: str | None = None) -> str:
    base = (
        ctx.agent_def.prompt
        or ctx.profile.persona.system_prompt
        or "你是一台家用服务机器人，回答简洁口语化，每次回复不超过 60 字。"
    )
    parts = [base]
    if ctx.memories:
        lines = "；".join(str(item.get("content")) for item in ctx.memories[:5])
        parts.append(f"关于用户的长期记忆：{lines}。")
    if ctx.active_task:
        parts.append(
            "当前任务状态："
            f"{ctx.active_task.get('task_id')} {ctx.active_task.get('status')}"
            f"，共 {ctx.active_task.get('total_steps', 0)} 步，"
            f"已完成 {ctx.active_task.get('done_steps', 0)} 步。"
        )
    if ctx.robot_health:
        health = ctx.robot_health
        battery = (health.get("battery") or {}).get("percent")
        status = health.get("health")
        if battery is not None:
            charging = "，正在充电" if (health.get("battery") or {}).get("charging") else ""
            parts.append(f"机器人电量 {battery}%{charging}，健康状态 {status}。")
        codes = [item.get("code") for item in health.get("errors") or [] if item.get("code")]
        if codes:
            parts.append("当前故障码：" + "、".join(codes) + "。")
    elif ctx.robot_state:
        battery = ctx.robot_state.get("battery")
        state = ctx.robot_state.get("state")
        if battery is not None:
            parts.append(f"机器人电量 {battery}%，状态 {state}。")
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def history_messages(ctx: AgentContext, limit: int = 10) -> list[dict]:
    cleaned: list[dict] = []
    for message in ctx.history[-limit:]:
        role = message.get("role")
        if role == "tool":
            if not message.get("tool_call_id"):
                continue
            cleaned.append(
                {
                    "role": "tool",
                    "tool_call_id": message["tool_call_id"],
                    "content": message.get("content") or "",
                }
            )
            continue
        if role not in {"user", "assistant"}:
            continue
        if message.get("tool_calls"):
            cleaned.append({"role": "assistant", "tool_calls": message["tool_calls"]})
            continue
        if message.get("content"):
            cleaned.append({"role": role, "content": message["content"]})
    return cleaned


def all_text(result: AgentResult) -> str:
    """同步结果文本（主要用于非流式/日志）。"""
    return result.text or ""
