"""工具注册表与联网检索 Provider（天气 / 新闻 / 股票统一走 web_search）。"""
from __future__ import annotations

import asyncio
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)
    error: str | None = None


class ToolProvider(Protocol):
    name: str

    async def fetch(self, args: dict[str, Any]) -> ToolResult: ...


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网检索公开信息，可查天气、新闻资讯、股票行情等。"
                "query 写完整自然语言检索词，例如「成都今天天气」「人形机器人最新新闻」「贵州茅台股价」"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "完整的检索语句"},
                },
                "required": ["query"],
            },
        },
    },
}


class VolcengineSearchProvider:
    """火山引擎联网搜索（豆包搜索 Custom 版）。"""

    name = "volcengine_search"

    def __init__(self, client: httpx.AsyncClient, api_key: str, endpoint: str):
        self.client = client
        self.api_key = api_key
        self.endpoint = endpoint
        self.fallback = FreeNewsProvider(client)

    async def fetch(self, args: dict[str, Any]) -> ToolResult:
        keyword = str(args.get("query") or args.get("keyword") or "").strip()
        if not self.api_key:
            logger.warning("未配置 DOUBAO_API_KEY，联网检索回退 RSS")
            return await self.fallback.fetch(args)
        payload = {
            "Query": keyword or "今日新闻",
            "SearchType": "web",
            "Count": 5,
            "Filter": {"NeedContent": False, "NeedUrl": True},
            "QueryControl": {"QueryRewrite": True},
        }
        try:
            response = await self.client.post(
                self.endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            body = response.json()
        except Exception as exc:
            logger.warning("火山引擎联网检索失败，回退 RSS: %s", exc)
            return await self.fallback.fetch(args)
        error = (body.get("ResponseMetadata") or {}).get("Error")
        if error:
            logger.warning("火山引擎联网检索返回错误，回退 RSS: %s", error)
            return await self.fallback.fetch(args)
        rows = (body.get("Result") or {}).get("WebResults") or []
        items: list[dict[str, Any]] = []
        for row in rows[:5]:
            title = (row.get("Title") or "").strip()
            if not title:
                continue
            items.append(
                {
                    "title": title,
                    "url": row.get("Url") or "",
                    "snippet": row.get("Snippet") or "",
                    "summary": row.get("Summary") or "",
                    "published_at": row.get("PublishTime") or "",
                    "site": row.get("SiteName") or "",
                }
            )
        if not items:
            return ToolResult(ok=False, error="没有检索到相关结果")
        summary = "检索到：" + "；".join(item["title"] for item in items[:3])
        return ToolResult(
            ok=True,
            data={"keyword": keyword, "summary": summary, "items": items},
            sources=[
                {"title": item["title"], "url": item["url"], "provider": "Volcengine"}
                for item in items
                if item["url"]
            ],
        )


class FreeNewsProvider:
    name = "free_news"

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def fetch(self, args: dict[str, Any]) -> ToolResult:
        keyword = str(args.get("query") or args.get("keyword") or "").strip()
        if keyword and keyword not in {"综合", "新闻", "资讯"}:
            url = (
                "https://news.google.com/rss/search?q="
                f"{urllib.parse.quote(keyword)}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
            )
        else:
            url = "https://news.google.com/rss?hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
        try:
            response = await self.client.get(url)
            response.raise_for_status()
            root = ET.fromstring(response.text)
        except Exception as exc:
            logger.warning("新闻查询失败: %s", exc)
            return ToolResult(ok=False, error="新闻服务暂不可用")
        items: list[dict[str, Any]] = []
        for node in root.findall(".//item")[:5]:
            title = (node.findtext("title") or "").strip()
            link = (node.findtext("link") or "").strip()
            published = (node.findtext("pubDate") or "").strip()
            if title:
                items.append({"title": title, "url": link, "published_at": published})
        if not items:
            return ToolResult(ok=False, error="没有检索到相关新闻")
        summary = "找到这些新闻：" + "；".join(item["title"].strip() for item in items[:3])
        return ToolResult(
            ok=True,
            data={"keyword": keyword, "summary": summary, "items": items},
            sources=[
                {"title": item["title"], "url": item["url"], "provider": "Google News"}
                for item in items
            ],
        )


class FakeSearchProvider:
    name = "volcengine_search"

    async def fetch(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or args.get("keyword") or "综合").strip() or "综合"
        if "股票" in query or "股价" in query:
            name = re.sub(r"(查询|看看|帮我|今天|现在|的|股票|股价|行情|多少钱|\?|？)", "", query)
            name = name.strip() or "上证指数"
            summary = f"{name} 现价 3200.00，涨跌 12.30（0.39%）。"
            source = {"title": f"{name}行情", "url": "https://gu.qq.com", "provider": "fake"}
        elif "天气" in query:
            city = next((city for city in ("北京", "上海", "成都", "广州", "深圳") if city in query), "北京")
            summary = f"{city}今天晴，气温 8 到 18℃，适合出门。"
            source = {
                "title": f"{city}天气",
                "url": f"https://wttr.in/{urllib.parse.quote(city)}",
                "provider": "fake",
            }
        else:
            summary = f"找到关于「{query}」的新闻：科技领域今天有不少新动态。"
            source = {"title": f"{query}新闻", "url": "https://news.google.com", "provider": "fake"}
        return ToolResult(
            ok=True,
            data={"query": query, "summary": summary},
            sources=[source],
        )


class ToolRegistry:
    """全局工具注册表：按 profile 的 provider 名称映射到具体实现。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.tool_timeout),
            headers={"User-Agent": "robot-agent-manager/1.0"},
            follow_redirects=True,
        )
        if settings.tools_mode == "fake":
            providers: list[ToolProvider] = [FakeSearchProvider()]
        else:
            providers = [
                VolcengineSearchProvider(
                    self.client, settings.doubao_api_key, settings.volcengine_search_url
                ),
            ]
        self.providers: dict[str, ToolProvider] = {provider.name: provider for provider in providers}

    def schemas(self, names: list[str]) -> list[dict[str, Any]]:
        return [TOOL_SCHEMAS[name] for name in names if name in TOOL_SCHEMAS]

    async def call(self, name: str, provider: str, args: dict[str, Any]) -> ToolResult:
        if name not in TOOL_SCHEMAS:
            return ToolResult(ok=False, error=f"未知工具 {name}")
        implementation = self.providers.get(provider)
        if implementation is None:
            return ToolResult(ok=False, error=f"未注册的 provider {provider}")
        attempts = self.settings.tool_retries + 1
        last_error = "工具调用失败"
        for attempt in range(attempts):
            try:
                result = await asyncio.wait_for(
                    implementation.fetch(args), timeout=self.settings.tool_timeout
                )
                if result.ok:
                    return result
                last_error = result.error or last_error
            except asyncio.TimeoutError:
                last_error = "工具调用超时"
            except Exception as exc:  # pragma: no cover - 外部服务异常
                last_error = str(exc)
            if attempt + 1 < attempts:
                await asyncio.sleep(0.2)
        return ToolResult(ok=False, error=last_error)

    async def close(self) -> None:
        await self.client.aclose()
