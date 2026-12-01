"""Agent 注册表。"""
from __future__ import annotations

from app.agents.base import BaseAgent
from app.profiles.schema import AgentDef

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {}


def register_agent(type_name: str):
    def decorator(cls: type[BaseAgent]) -> type[BaseAgent]:
        cls.type = type_name
        AGENT_REGISTRY[type_name] = cls
        return cls

    return decorator


def registered_types() -> set[str]:
    return set(AGENT_REGISTRY)


def create_agent(definition: AgentDef) -> BaseAgent:
    cls = AGENT_REGISTRY.get(definition.type)
    if cls is None:
        raise KeyError(f"未注册的 Agent 类型: {definition.type}")
    return cls()
