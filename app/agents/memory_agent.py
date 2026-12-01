"""记忆管理 Agent。"""
from __future__ import annotations

from app.agents.base import AgentContext, AgentResult, BaseAgent, build_system_prompt, history_messages, text_result
from app.agents.registry import register_agent


@register_agent("memory")
class MemoryAgent(BaseAgent):
    label = "记忆管理"

    async def handle(self, ctx: AgentContext) -> AgentResult:
        extra = (
            "你有长期记忆管理能力。根据用户输入输出 JSON："
            '{"action":"list|remember|forget_last|clear_all","content":"可选，remember 时要记住的内容"}。'
            "用户查看记忆用 list；明确要求记住用 remember；忘掉最近一条用 forget_last；清空用 clear_all。"
        )
        messages = [
            {"role": "system", "content": build_system_prompt(ctx, extra)},
            *history_messages(ctx, limit=6),
            {"role": "user", "content": ctx.query},
        ]
        command = await ctx.llm.chat_json(
            messages,
            purpose="memory_command",
            meta={"query": ctx.query, "memories": ctx.memories},
        )
        action = str(command.get("action") or "list")

        if action == "remember":
            content = str(command.get("content") or "").strip()
            if not content:
                return text_result("你想让我记住什么？")
            await ctx.memory.add_memory(
                user_id=ctx.user_id,
                content=content,
                type_="preference" if "喜欢" in content else "fact",
                confidence=0.8,
                session_id=ctx.session_id,
            )
            return text_result(f"好的，我记住了：{content}。")

        if action == "forget_last":
            latest = await ctx.memory.latest_in_session(ctx.user_id, ctx.session_id)
            if latest is None:
                return text_result("当前会话我还没有写过记忆，你指的是哪一条？")
            await ctx.memory.delete(ctx.user_id, latest["memory_id"])
            return text_result(f"好的，已忘掉：{latest['content']}。")

        if action == "clear_all":
            count = await ctx.memory.clear_all(ctx.user_id)
            return text_result(f"已清空全部长期记忆，共 {count} 条。")

        memories = await ctx.memory.list_memories(ctx.user_id, limit=10)
        if not memories:
            return text_result("我还没有记住关于你的事情。")
        lines = "；".join(f"- {item['content']}" for item in memories)
        return text_result(f"我记得这些：{lines}。")
