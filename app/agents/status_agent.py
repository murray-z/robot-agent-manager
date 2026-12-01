"""本体状态 Agent：查询电量、健康、故障与当前任务进度。"""
from __future__ import annotations

import json
import logging

from app.agents.base import AgentContext, AgentResult, BaseAgent, text_result
from app.agents.registry import register_agent
from app.utils import now_ts

logger = logging.getLogger(__name__)

_MOTION_LABELS = {
    "idle": "空闲",
    "executing": "执行中",
    "paused": "已暂停",
    "error": "异常",
}
_HEALTH_LABELS = {"ok": "正常", "degraded": "部分异常", "error": "异常"}
_TASK_LABELS = {
    "created": "已创建",
    "dispatched": "已下发",
    "running": "执行中",
    "paused": "已暂停",
    "interrupted": "已中断",
    "success": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
    "timeout": "超时",
}


@register_agent("status")
class StatusAgent(BaseAgent):
    """基于本体快照回答，数值由模型原样引用，缺数据时回退确定性文本。"""

    type = "status"
    label = "本体状态"

    async def handle(self, ctx: AgentContext) -> AgentResult:
        facts = self._facts(ctx)
        fallback = self._describe(ctx)
        if not facts:
            return text_result(fallback)
        system = (
            f"你是机器人「{ctx.profile.persona.name}」。根据下面这份本体上报数据回答用户问题。"
            "只能使用数据里出现的字段和数值；数据里没有的信息就说暂时没有这项数据，不要编造。"
            "回答口语化、简短，不超过40个字，不要加引号或“回答：”前缀。"
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"用户问题：{ctx.query}\n"
                    f"上报数据：{json.dumps(facts, ensure_ascii=False)}"
                ),
            },
        ]
        try:
            result = await ctx.llm.chat(
                messages, meta={"purpose": "status_answer", "fallback": fallback}
            )
            text = (result.content or "").strip().strip("「」\"'“”")
        except Exception as exc:
            logger.warning("本体状态回答生成失败，回退确定性文本: %s", exc)
            text = ""
        return text_result(text or fallback)

    def _facts(self, ctx: AgentContext) -> dict:
        health = ctx.robot_health or {}
        state = ctx.robot_state or {}
        battery = health.get("battery") or {}
        facts: dict = {}

        percent = battery.get("percent")
        if percent is None:
            percent = state.get("battery")
        if percent is not None:
            facts["电量百分比"] = round(float(percent), 1)
        if "charging" in battery:
            facts["正在充电"] = bool(battery.get("charging"))
        if battery.get("voltage") is not None:
            facts["电压V"] = battery.get("voltage")
        if health.get("health"):
            facts["健康状态"] = _HEALTH_LABELS.get(health["health"], health["health"])
        problems = [
            {"组件": item.get("name"), "状态": item.get("status"), "说明": item.get("detail")}
            for item in health.get("components") or []
            if item.get("status") != "ok"
        ]
        if problems:
            facts["异常组件"] = problems
        errors = [
            {"故障码": item.get("code"), "说明": item.get("message")}
            for item in health.get("errors") or []
            if item.get("code")
        ]
        if errors:
            facts["故障"] = errors
        if health.get("resources"):
            facts["资源"] = health["resources"]
        if state.get("state"):
            facts["运动状态"] = _MOTION_LABELS.get(state["state"], state["state"])
        task = ctx.active_task
        if task:
            facts["当前任务"] = {
                "状态": _TASK_LABELS.get(task.get("status"), task.get("status")),
                "进度": f"{task.get('done_steps', 0)}/{task.get('total_steps', 0)} 步",
            }
        return facts

    def _describe(self, ctx: AgentContext) -> str:
        health = ctx.robot_health or {}
        state = ctx.robot_state or {}
        battery_info = health.get("battery") or {}
        parts: list[str] = []

        percent = battery_info.get("percent")
        if percent is None:
            percent = state.get("battery")
        if percent is not None:
            suffix = "，正在充电" if battery_info.get("charging") else ""
            parts.append(f"当前电量 {float(percent):.0f}%{suffix}")
        if battery_info.get("voltage") is not None:
            parts.append(f"电压 {battery_info.get('voltage')}V")

        health_status = health.get("health")
        if health_status:
            parts.append(f"健康状态{_HEALTH_LABELS.get(health_status, health_status)}")

        problems = [
            item for item in health.get("components") or [] if item.get("status") != "ok"
        ]
        if problems:
            detail = "、".join(
                f"{item.get('name')}({item.get('detail') or item.get('status')})"
                for item in problems
            )
            parts.append(f"异常组件：{detail}")

        codes = [item.get("code") for item in health.get("errors") or [] if item.get("code")]
        if codes:
            parts.append("故障码：" + "、".join(codes))

        motion = state.get("state")
        if motion:
            parts.append(f"运动状态{_MOTION_LABELS.get(motion, motion)}")

        task = ctx.active_task
        if task:
            label = _TASK_LABELS.get(task.get("status"), task.get("status"))
            parts.append(
                f"当前任务{label}，进度 {task.get('done_steps', 0)}/"
                f"{task.get('total_steps', 0)} 步"
            )

        if not parts:
            return "我还没收到本体状态上报，暂时查不到电量和健康信息。"

        text = "；".join(parts) + "。"
        if self._stale(ctx, health):
            text += "这份数据可能有点过期，以机器人实际显示为准。"
        return text

    def _stale(self, ctx: AgentContext, health: dict) -> bool:
        reported_at = health.get("reported_at")
        if not reported_at or not ctx.settings:
            return False
        interval = getattr(ctx.settings, "health_interval", 300.0)
        return now_ts() - float(reported_at) / 1000.0 > interval * 3
