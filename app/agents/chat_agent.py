"""闲聊与兜底 Agent。"""
from __future__ import annotations

from app.agents.base import AgentContext, AgentResult, BaseAgent, build_system_prompt, history_messages
from app.agents.registry import register_agent


@register_agent("chat")
class ChatAgent(BaseAgent):
    label = "闲聊"

    async def handle(self, ctx: AgentContext) -> AgentResult:
        messages = [
            {"role": "system", "content": build_system_prompt(ctx)},
            *history_messages(ctx, limit=10),
            {"role": "user", "content": ctx.query},
        ]
        stream = ctx.llm.stream(messages, meta={"fallback": ctx.profile.persona.fallback})
        return AgentResult(kind="chat", text_stream=stream)
