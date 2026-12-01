"""工具类 Agent：天气 / 新闻 / 股票，统一走 web_search 联网检索。"""
from __future__ import annotations

import json
import logging
import re

from app.agents.base import AgentContext, AgentResult, BaseAgent, build_system_prompt, history_messages, text_result
from app.agents.registry import register_agent
from app.utils import json_dumps

logger = logging.getLogger(__name__)

_KNOWN_CITIES = ("北京", "上海", "广州", "深圳", "杭州", "成都", "南京", "武汉", "西安", "重庆", "苏州")

_TOPIC_HINTS = {
    "weather": "用户要查询天气，检索词必须包含城市和「天气」，例如「成都今天天气」。",
    "news": "用户要查询新闻资讯，检索词写清主题，例如「人形机器人最新新闻」。",
    "stock": "用户要查询股票行情，检索词写清股票名称或代码，例如「贵州茅台股价」。",
}


def extract_city(query: str) -> str | None:
    for city in _KNOWN_CITIES:
        if city in query:
            return city
    match = re.search(r"([\u4e00-\u9fa5]{2,8})(?:市|的)?(?:今天|明天|现在)?的?天气", query)
    if match:
        city = match.group(1)
        for token in (
            "查询",
            "帮我",
            "看看",
            "请问",
            "今天",
            "明天",
            "告诉我",
            "然后",
            "并且",
            "并",
            "顺便",
        ):
            city = city.replace(token, "")
        if city:
            return city
    return None


class ToolAgent(BaseAgent):
    type = "tool"
    label = "工具问答"

    async def handle(self, ctx: AgentContext) -> AgentResult:
        agent_def = ctx.agent_def
        tool_names = [
            name
            for name in agent_def.tools
            if ctx.profile.tool_def(name) is not None and ctx.profile.tool_def(name).enabled
        ]
        if not tool_names:
            return text_result(ctx.profile.persona.fallback or "这个我暂时查不到。")

        topic = agent_def.name
        hint = _TOPIC_HINTS.get(topic)
        extra = f"你可以使用这些工具：{', '.join(tool_names)}。"
        if hint:
            extra += hint
        extra += "查到结果后用一句话中文总结，不要编造。"

        query = ctx.query
        city: str | None = None
        if topic == "weather":
            city = extract_city(query)
            if not city:
                city = await ctx.memory.get_key_value(ctx.user_id, "home_city") if ctx.memory else None
                if not city:
                    return text_result("你在哪个城市？告诉我城市名，我来帮你查天气。")
                query = f"{city} 今天天气"

        messages = [
            {"role": "system", "content": build_system_prompt(ctx, extra)},
            *history_messages(ctx, limit=6),
            {"role": "user", "content": query},
        ]

        try:
            first = await ctx.llm.chat(messages, tools=ctx.tools.schemas(tool_names))
        except Exception as exc:
            logger.warning("工具 Agent 调用失败: %s", exc)
            return text_result("暂时查不到，请稍后再试。")

        if not first.tool_calls:
            return text_result(first.content or ctx.profile.persona.fallback or "暂时查不到。")

        call = first.tool_calls[0]
        if call.name not in tool_names:
            logger.warning("模型尝试调用未授权工具: %s", call.name)
            return text_result("这个工具我没有权限使用。")

        arguments = dict(call.arguments or {})
        query_text = str(arguments.get("query") or "").strip()
        if topic == "weather":
            if not query_text or (city and city not in query_text):
                query_text = f"{city} 今天天气" if city else (query_text or query)
        elif not query_text:
            query_text = query
        arguments = {"query": query_text}

        tool_def = ctx.profile.tool_def(call.name)
        result = await ctx.tools.call(call.name, tool_def.provider, arguments)
        if not result.ok:
            logger.warning("工具 %s 调用失败: %s", call.name, result.error)
            return text_result("暂时查不到，稍后再试。")

        payload = {
            "ok": True,
            "summary": result.data.get("summary", ""),
            "data": result.data,
        }
        followup = messages + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json_dumps(payload),
            },
        ]
        stream = ctx.llm.stream(followup, meta={"fallback": ctx.profile.persona.fallback})
        return AgentResult(kind="chat", text_stream=stream, sources=result.sources)


@register_agent("tool")
class WeatherAgent(ToolAgent):
    label = "天气"
