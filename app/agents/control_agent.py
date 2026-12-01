"""机器人控制 Agent：把自然语言拆解为任务草稿。"""
from __future__ import annotations

import json

from app.agents.base import AgentContext, AgentResult, BaseAgent, build_system_prompt, history_messages
from app.agents.registry import register_agent


@register_agent("task")
class ControlAgent(BaseAgent):
    label = "机器人控制"

    async def handle(self, ctx: AgentContext) -> AgentResult:
        capabilities = ctx.profile.capabilities_summary(ctx.agent_def.name)
        schema_text = json.dumps(capabilities, ensure_ascii=False)
        target = (ctx.goal or ctx.query).strip()
        extra = (
            "你是机器人动作规划器。只能使用下面列出的能力（JSON），不得编造 domain/intent。"
            "输出 JSON：{\"mode\":\"serial|parallel\",\"steps\":[{\"domain\":\"..\",\"intent\":\"..\","
            "\"slots\":{...}}]}。用户说“同时/一边…一边”时用 parallel，其余用 serial。"
            "缺少必填参数时不要猜测，省略该 slot 由系统追问。"
            "只规划「本轮目标」中属于机器人动作的部分；完整输入里属于其他能力的内容"
            "（天气、新闻、闲聊、记忆等）一律忽略，不要为它们生成步骤。"
            "只处理本轮用户输入，不要重复执行历史对话中已经执行过的动作。"
            f"\n可用能力：{schema_text}"
        )
        messages = [
            {"role": "system", "content": build_system_prompt(ctx, extra)},
            *history_messages(ctx, limit=6),
            {
                "role": "user",
                "content": f"本轮目标：{target}\n完整输入：{ctx.query}",
            },
        ]
        draft = await ctx.llm.chat_json(
            messages,
            purpose="task_plan",
            meta={
                "query": ctx.query,
                "capabilities": capabilities,
                "max_steps": ctx.profile.safety.max_steps_per_task,
                "agent": ctx.agent_def.name,
            },
        )
        return AgentResult(kind="task", task_draft=draft)
