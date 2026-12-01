"""大模型抽象：DashScope（OpenAI 兼容）与 Fake 实现。"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

import numpy as np

from app.config import Settings
from app.utils import extract_json

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    async def chat(
        self, messages: list[dict], tools: list[dict] | None = None, meta: dict | None = None
    ) -> ChatResult: ...

    def stream(self, messages: list[dict], meta: dict | None = None) -> AsyncIterator[str]: ...

    async def chat_json(
        self, messages: list[dict], purpose: str, meta: dict | None = None
    ) -> dict: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


# ---------------------------------------------------------------------------
# DashScope / OpenAI 兼容
# ---------------------------------------------------------------------------


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings):
        from openai import AsyncOpenAI

        if not settings.llm_api_key:
            raise RuntimeError("缺少 LLM_API_KEY / DASHSCOPE_API_KEY")
        self.settings = settings
        self.model = settings.llm_model
        self.client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout,
        )

    async def chat(
        self, messages: list[dict], tools: list[dict] | None = None, meta: dict | None = None
    ) -> ChatResult:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"
        response = await self.client.chat.completions.create(**params)
        message = response.choices[0].message
        calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=extract_json(call.function.arguments or "") or {},
                )
            )
        return ChatResult(content=message.content or "", tool_calls=calls)

    async def stream(self, messages: list[dict], meta: dict | None = None) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.7, stream=True
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async def chat_json(
        self, messages: list[dict], purpose: str, meta: dict | None = None
    ) -> dict:
        payload = list(messages) + [
            {"role": "system", "content": "只输出一个 JSON 对象，不要输出解释或代码块。"}
        ]
        content = ""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=payload,
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
        except Exception as exc:  # 部分模型/区域不支持 json_object
            logger.warning("JSON 模式不可用，降级为普通输出: %s", exc)
            response = await self.client.chat.completions.create(
                model=self.model, messages=payload, temperature=0.2
            )
            content = response.choices[0].message.content or ""
        data = extract_json(content)
        if data:
            return data
        # 一次纠正重试
        payload.append({"role": "assistant", "content": content})
        payload.append({"role": "user", "content": "上面的输出不是合法 JSON，请重新只输出 JSON。"})
        response = await self.client.chat.completions.create(
            model=self.model, messages=payload, temperature=0.1
        )
        return extract_json(response.choices[0].message.content or "")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        params: dict[str, Any] = {
            "model": self.settings.embedding_model,
            "input": texts,
            "encoding_format": "float",
        }
        try:
            response = await self.client.embeddings.create(
                dimensions=self.settings.embedding_dims, **params
            )
        except Exception:
            response = await self.client.embeddings.create(**params)
        return [item.embedding for item in response.data]


# ---------------------------------------------------------------------------
# Fake LLM：用于测试与离线联调（确定性规则实现）
# ---------------------------------------------------------------------------

_UNSUPPORTED_VERBS = ("飞", "跳舞", "做饭", "游泳", "洗碗", "爬墙", "开车")

_CN_NUM = r"[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十百千半]+"


class FakeLLM:
    """按 purpose 返回确定性结果的假模型，覆盖路由/拆解/记忆/工具流程。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings
        self.dims = settings.embedding_dims if settings else 1024
        self.calls: list[dict] = []

    # ---- chat / stream ----
    async def chat(
        self, messages: list[dict], tools: list[dict] | None = None, meta: dict | None = None
    ) -> ChatResult:
        query = _last_user(messages)
        if tools:
            tool_name = _pick_tool(query, tools)
            if tool_name and not any(m.get("role") == "tool" for m in messages):
                return ChatResult(
                    tool_calls=[
                        ToolCall(
                            id=f"call_{len(self.calls)}",
                            name=tool_name,
                            arguments=_tool_args(tool_name, query),
                        )
                    ]
                )
        return ChatResult(content=self._answer(query, meta, messages))

    async def stream(self, messages: list[dict], meta: dict | None = None) -> AsyncIterator[str]:
        query = _last_user(messages)
        text = self._answer(query, meta, messages)
        for piece in _chunk(text):
            yield piece
            await asyncio.sleep(0)

    def _answer(self, query: str, meta: dict | None, messages: list[dict] | None = None) -> str:
        fallback = (meta or {}).get("fallback") or "这个我暂时做不到。"
        purpose = (meta or {}).get("purpose")
        if purpose == "task_notice_success":
            return "好啦，动作已经完成，还需要我做什么吗？"
        if purpose == "task_notice_failed":
            return "这次没成功，要我重试一下吗？"
        if purpose == "task_notice_interrupted":
            return "刚才连接断了，要我重新开始吗？"
        if purpose == "status_answer":
            return (meta or {}).get("fallback") or "暂时查不到本体状态数据。"
        if any(verb in query for verb in _UNSUPPORTED_VERBS):
            return fallback
        tool_text = _tool_summary_from_messages(messages or [])
        if tool_text:
            return tool_text
        if "你好" in query or "hello" in query.lower():
            return "你好呀，我是小云，有什么可以帮你？"
        if "天气" in query:
            city = _extract_city(query)
            if city:
                return f"{city}今天晴，气温 18 到 26℃，适合出门。"
            return "你所在的城市是哪里？告诉我城市名我就帮你查。"
        if "新闻" in query:
            return "我找到几条新闻：今天科技领域有不少新动态，需要我详细说说吗？"
        if "股票" in query:
            return "股票查询暂时不可用，稍后再试试吧。"
        if "谢谢" in query:
            return "不客气，有需要随时叫我。"
        return f"好的，我听到你说：{query}"

    # ---- 结构化输出 ----
    async def chat_json(
        self, messages: list[dict], purpose: str, meta: dict | None = None
    ) -> dict:
        self.calls.append({"purpose": purpose, "meta": meta or {}})
        query = _last_user(messages)
        meta = meta or {}
        if purpose == "router":
            return {"units": _fake_route(query, meta)}
        if purpose == "task_plan":
            return _fake_plan(query)
        if purpose == "memory_summary":
            return {"memories": _fake_memories(messages)}
        if purpose == "memory_conflict":
            return {"action": "keep"}
        if purpose == "memory_command":
            return _fake_memory_command(str(meta.get("query") or query))
        if purpose == "task_control":
            return _fake_task_control(str(meta.get("query") or query), meta.get("active_task"))
        return {}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            vector = np.zeros(self.dims, dtype=np.float32)
            for char in text:
                index = int(hashlib.md5(char.encode("utf-8")).hexdigest(), 16) % self.dims
                vector[index] += 1.0
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector /= norm
            result.append(vector.tolist())
        return result


def _last_user(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _chunk(text: str, size: int = 12) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


def _extract_city(query: str) -> str | None:
    for city in ("北京", "上海", "广州", "深圳", "杭州", "成都", "南京", "武汉", "西安"):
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
        return city or None
    return None


def _pick_tool(query: str, tools: list[dict]) -> str | None:
    names = [tool.get("function", {}).get("name") for tool in tools]
    topics = ("天气", "新闻", "资讯", "股票", "股价")
    if "web_search" in names and any(token in query for token in topics):
        return "web_search"
    return None


def _tool_args(tool_name: str, query: str) -> dict:
    if tool_name != "web_search":
        return {}
    if "天气" in query:
        city = _extract_city(query)
        return {"query": f"{city} 今天天气" if city else "今天天气"}
    if "股票" in query or "股价" in query:
        keyword = re.sub(r".*(查询|看看|帮我)|股票|股价|行情|指数|多少钱", "", query).strip("，。 ")
        return {"query": f"{keyword or '上证指数'} 股价"}
    keyword = re.sub(r".*(查询|搜索|看看|帮我|关于)|新闻|资讯|头条", "", query).strip("，。 ")
    return {"query": keyword or "今日新闻"}


def _tool_summary_from_messages(messages: list[dict]) -> str | None:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        payload = extract_json(str(message.get("content") or ""))
        summary = payload.get("summary")
        if not summary and isinstance(payload.get("data"), dict):
            summary = payload["data"].get("summary")
        if summary:
            return f"我查到了：{summary}"
    return None


def _fake_route(query: str, meta: dict) -> list[dict]:
    agents = meta.get("agents") or []
    by_type: dict[str, list[dict]] = {}
    for agent in agents:
        by_type.setdefault(agent.get("type", ""), []).append(agent)

    def find_agent(agent_type: str, tool: str | None = None) -> str | None:
        candidates = by_type.get(agent_type) or []
        if tool:
            for agent in candidates:
                if tool in (agent.get("tools") or []):
                    return agent.get("name")
            return None
        return candidates[0].get("name") if candidates else None

    def find_tool_agent(*names: str) -> str | None:
        for agent in by_type.get("tool") or []:
            if agent.get("name") in names:
                return agent.get("name")
        return None

    hits: list[tuple[int, str, str]] = []

    weather_pos = query.find("天气")
    if weather_pos >= 0:
        name = find_tool_agent("weather")
        if name:
            hits.append((weather_pos, name, "查询天气"))
    news_pos = min([p for p in (query.find("新闻"), query.find("资讯")) if p >= 0], default=-1)
    if news_pos >= 0:
        name = find_tool_agent("news")
        if name:
            hits.append((news_pos, name, "检索新闻"))
    stock_pos = min([p for p in (query.find("股票"), query.find("股价")) if p >= 0], default=-1)
    if stock_pos >= 0:
        name = find_tool_agent("stock")
        if name:
            hits.append((stock_pos, name, "查询股票"))
    memory_pos = min(
        [p for p in (query.find("记住"), query.find("忘掉"), query.find("记忆")) if p >= 0],
        default=-1,
    )
    if memory_pos >= 0:
        name = find_agent("memory")
        if name:
            hits.append((memory_pos, name, "管理记忆"))
    status_pos = min(
        [
            p
            for p in (
                query.find("电量"),
                query.find("电压"),
                query.find("还有多少电"),
                query.find("健康"),
                query.find("故障"),
            )
            if p >= 0
        ],
        default=-1,
    )
    if status_pos >= 0:
        name = find_agent("status")
        if name:
            hits.append((status_pos, name, "查询本体状态"))
    taskctl_pos = min(
        [
            p
            for p in (
                query.find("在做什么"),
                query.find("还剩"),
                query.find("进度"),
                query.find("暂停"),
                query.find("继续"),
            )
            if p >= 0
        ],
        default=-1,
    )
    if taskctl_pos >= 0 and status_pos < 0:
        name = find_agent("taskctl")
        if name:
            hits.append((taskctl_pos, name, "任务控制"))
    control_pos = _control_position(query)
    if control_pos >= 0:
        name = find_agent("task")
        if name:
            hits.append((control_pos, name, "执行机器人动作"))

    if not hits:
        chat_name = find_agent("chat")
        return [{"agent": chat_name, "goal": query}] if chat_name else []

    hits.sort(key=lambda item: item[0])
    units: list[dict] = []
    seen: set[str] = set()
    for _, name, goal in hits:
        if name in seen or not name:
            continue
        seen.add(name)
        units.append({"agent": name, "goal": goal})
    return units[:5]


_CONTROL_WORDS = (
    "前进",
    "向前",
    "往前走",
    "后退",
    "向后",
    "左转",
    "向左",
    "右转",
    "向右",
    "导航",
    "带我去",
    "播放",
    "放首歌",
    "音乐",
    "停止",
    "停下",
    "停下来",
    "急停",
    "别动",
    "旋转",
)


def _control_position(query: str) -> int:
    positions = [query.find(word) for word in _CONTROL_WORDS if query.find(word) >= 0]
    return min(positions) if positions else -1


def _fake_plan(query: str) -> dict:
    steps: list[tuple[int, dict]] = []

    def add(position: int, domain: str, intent: str, slots: dict) -> None:
        steps.append((position, {"domain": domain, "intent": intent, "slots": slots}))

    for match in re.finditer(
        rf"(?:向前|前进|往前|向前走|往前走)(?:走|移动)?\s*({_CN_NUM})?\s*(米|公里|千米|厘米|m|km|cm)?",
        query,
    ):
        number = match.group(1)
        unit = match.group(2) or "m"
        slots = {}
        if number:
            slots["distance"] = f"{number}{unit}"
        add(match.start(), "control", "forward", slots)

    for match in re.finditer(
        rf"(?:向后|后退|往后|倒退)(?:走|移动)?\s*({_CN_NUM})?\s*(米|公里|千米|厘米|m|km|cm)?",
        query,
    ):
        number = match.group(1)
        unit = match.group(2) or "m"
        slots = {}
        if number:
            slots["distance"] = f"{number}{unit}"
        add(match.start(), "control", "backward", slots)

    for match in re.finditer(
        rf"(?:向左转|左转|往左转)\s*({_CN_NUM})?\s*(度|°)?", query
    ):
        number = match.group(1)
        slots = {"angle": f"{number}度"} if number else {}
        add(match.start(), "control", "turn_left", slots)

    for match in re.finditer(
        rf"(?:向右转|右转|往右转)\s*({_CN_NUM})?\s*(度|°)?", query
    ):
        number = match.group(1)
        slots = {"angle": f"{number}度"} if number else {}
        add(match.start(), "control", "turn_right", slots)

    for match in re.finditer(rf"(?:原地)?旋转\s*({_CN_NUM})?\s*(?:度|°)", query):
        number = match.group(1)
        slots = {"angle": f"{number}度"} if number else {}
        add(match.start(), "control", "spin", slots)

    for match in re.finditer(r"(?:导航到|导航去|带我去|前往)([\u4e00-\u9fa5A-Za-z0-9]{1,12})", query):
        add(match.start(), "control", "navigate", {"place": match.group(1)})

    for match in re.finditer(r"(?:播放|放一首|来一首|放)([^，。,\s]{0,12})", query):
        song = match.group(1)
        if song in {"音乐", "首歌", "歌", ""}:
            slots = {}
        else:
            slots = {"song": song}
        add(match.start(), "music", "play", slots)

    music_stop_pos = min(
        [
            p
            for p in (
                query.find("停止播放"),
                query.find("关掉音乐"),
                query.find("把音乐关掉"),
                query.find("停止音乐"),
                query.find("别放了"),
            )
            if p >= 0
        ],
        default=-1,
    )
    if music_stop_pos >= 0:
        add(music_stop_pos, "music", "stop", {})

    music_pause_pos = min(
        [p for p in (query.find("暂停播放"), query.find("暂停音乐")) if p >= 0], default=-1
    )
    if music_pause_pos >= 0:
        add(music_pause_pos, "music", "pause", {})

    for match in re.finditer(r"停止(?!播放|音乐)|停下|停下来|急停|别动", query):
        add(match.start(), "control", "stop", {})

    if not steps:
        return {"mode": "serial", "steps": []}

    # 去重：同一位置同一 intent 只保留一次
    unique: dict[tuple[int, str], dict] = {}
    for position, step in steps:
        unique.setdefault((position, step["intent"]), step)
    ordered = [step for _, step in sorted(unique.items(), key=lambda item: item[0][0])]

    mode = "parallel" if ("同时" in query or "一边" in query) and len(ordered) > 1 else "serial"
    return {"mode": mode, "steps": ordered}


def _fake_memories(messages: list[dict]) -> list[dict]:
    entries: list[dict] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        text = str(message.get("content") or "")
        match = re.search(r"我叫([\u4e00-\u9fa5A-Za-z0-9]{1,12})", text)
        if match:
            entries.append(
                {
                    "type": "fact",
                    "content": f"用户叫{match.group(1)}",
                    "key": "name",
                    "value": match.group(1),
                    "confidence": 0.9,
                }
            )
        match = re.search(r"我喜欢([^，。！？\s]{1,20})", text)
        if match:
            entries.append(
                {
                    "type": "preference",
                    "content": f"用户喜欢{match.group(1)}",
                    "confidence": 0.85,
                }
            )
        match = re.search(r"我住在([\u4e00-\u9fa5]{2,10})", text)
        if match:
            entries.append(
                {
                    "type": "fact",
                    "content": f"用户住在{match.group(1)}",
                    "key": "home_city",
                    "value": match.group(1),
                    "confidence": 0.9,
                }
            )
        if "不吃辣" in text:
            entries.append(
                {"type": "preference", "content": "用户不吃辣", "confidence": 0.9}
            )
    # 同一 key 只留最后一条
    deduped: dict[str, dict] = {}
    for entry in entries:
        key = entry.get("key") or entry["content"]
        deduped[key] = entry
    return list(deduped.values())


def _fake_memory_command(query: str) -> dict:
    if "清空" in query or "全部删除" in query:
        return {"action": "clear_all"}
    if "忘掉" in query or "忘记" in query or "删除记忆" in query:
        return {"action": "forget_last"}
    if "记住" in query:
        content = query.split("记住", 1)[1].strip("，。 ")
        return {"action": "remember", "content": content}
    return {"action": "list"}


def _fake_task_control(query: str, active_task: dict | None) -> dict:
    if "暂停" in query:
        return {"action": "pause"}
    if "继续" in query:
        return {"action": "resume"}
    if any(word in query for word in ("取消", "停下", "停止", "急停")):
        return {"action": "cancel"}
    return {"action": "query"}


def create_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "fake":
        return FakeLLM(settings)
    return OpenAICompatibleLLM(settings)
