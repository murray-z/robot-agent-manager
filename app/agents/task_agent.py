"""任务查询与控制 Agent。"""
from __future__ import annotations

import json

from app.agents.base import AgentContext, AgentResult, BaseAgent, build_system_prompt, history_messages, text_result
from app.agents.registry import register_agent

_NLG = {
    "pause": "好的，这就暂停",
    "resume": "好的，继续执行",
    "cancel": "好的，这就停下",
}

_STATUS_TEXT = {
    "created": "已创建",
    "dispatched": "已下发",
    "running": "执行中",
    "paused": "已暂停",
    "interrupted": "已中断",
    "success": "已完成",
    "failed": "已失败",
    "cancelled": "已取消",
    "timeout": "已超时",
}


@register_agent("taskctl")
class TaskAgent(BaseAgent):
    label = "任务控制"

    async def handle(self, ctx: AgentContext) -> AgentResult:
        extra = (
            "你负责任务查询与控制。根据用户输入输出 JSON："
            '{"action":"query|pause|resume|cancel"}。'
            "查询进度用 query；暂停、继续、取消分别对应 pause/resume/cancel。"
            f"\n当前任务：{json.dumps(ctx.active_task or {}, ensure_ascii=False)}"
        )
        messages = [
            {"role": "system", "content": build_system_prompt(ctx, extra)},
            *history_messages(ctx, limit=6),
            {"role": "user", "content": ctx.query},
        ]
        decision = await ctx.llm.chat_json(
            messages,
            purpose="task_control",
            meta={"query": ctx.query, "active_task": ctx.active_task},
        )
        action = str(decision.get("action") or "query")

        if action in {"pause", "resume", "cancel"}:
            if not ctx.active_task:
                return text_result("现在没有正在执行的任务。")
            return AgentResult(
                kind="control",
                control={
                    "action": action,
                    "task_id": ctx.active_task["task_id"],
                    "nlg": _NLG.get(action, ""),
                },
            )

        active = ctx.active_task
        if not active:
            return text_result("现在没有正在执行的任务。")
        task_id = active.get("task_id")
        status = _STATUS_TEXT.get(active.get("status"), active.get("status"))
        total = active.get("total_steps", 0)
        done = active.get("done_steps", 0)
        current = active.get("current_step") or "无"
        return text_result(
            f"当前任务 {task_id} {status}，共 {total} 步，已完成 {done} 步，当前步骤 {current}。"
        )
