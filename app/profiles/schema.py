"""本体能力 profile 的 Pydantic 模型与校验规则。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROBOT_TYPE_RE = re.compile(r"^[a-z0-9_]{1,32}$")
AGENT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
INTENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


class ProfileError(Exception):
    """profile 非法。"""


class SlotDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: Literal["number", "string", "enum", "boolean"] = "string"
    required: bool = False
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    values: list[str] | None = None

    @field_validator("name")
    @classmethod
    def _name_valid(cls, value: str) -> str:
        if not re.match(r"^[a-z][a-z0-9_]*$", value):
            raise ValueError(f"slot 名称不合法: {value}")
        return value


class IntentDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str
    description: str = ""
    resource: str | None = None
    timeout_ms: int = 60000
    risk: Literal["low", "medium", "high"] = "low"
    nlg_template: str | None = None
    slots: list[SlotDef] = Field(default_factory=list)

    @field_validator("intent")
    @classmethod
    def _intent_valid(cls, value: str) -> str:
        if not INTENT_RE.match(value):
            raise ValueError(f"intent 名称不合法: {value}")
        return value

    def slot_map(self) -> dict[str, SlotDef]:
        return {slot.name: slot for slot in self.slots}

    @property
    def effective_resource(self) -> str:
        return self.resource or ""


class DomainDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: str
    intents: list[IntentDef] = Field(default_factory=list)

    def intent_map(self) -> dict[str, IntentDef]:
        return {intent.intent: intent for intent in self.intents}


class AgentDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: str
    enabled: bool = True
    description: str = ""
    prompt: str | None = None
    tools: list[str] = Field(default_factory=list)
    capabilities: list[DomainDef] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_valid(cls, value: str) -> str:
        if not AGENT_NAME_RE.match(value):
            raise ValueError(f"agent 名称不合法: {value}")
        return value


class ToolDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    enabled: bool = True
    provider: str
    params: dict = Field(default_factory=dict)


class PersonaDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "小云"
    system_prompt: str = ""
    greeting: str = ""
    fallback: str = ""
    notifications: dict[str, str] = Field(default_factory=dict)


class SafetyDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    emergency_stop_intent: str
    max_steps_per_task: int = 20
    parallel_allowed_domains: list[str] = Field(default_factory=list)


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    robot_type: str
    name: str = ""
    robot_model: str = ""
    version: str = "1.0.0"
    persona: PersonaDef = Field(default_factory=PersonaDef)
    tools: list[ToolDef] = Field(default_factory=list)
    agents: list[AgentDef] = Field(default_factory=list)
    safety: SafetyDef

    # ---- 便捷访问 ----
    def enabled_agents(self) -> list[AgentDef]:
        return [agent for agent in self.agents if agent.enabled]

    def agent_by_name(self, name: str) -> AgentDef | None:
        for agent in self.enabled_agents():
            if agent.name == name:
                return agent
        return None

    def chat_agent(self) -> AgentDef | None:
        for agent in self.enabled_agents():
            if agent.type == "chat":
                return agent
        return None

    def tool_def(self, name: str) -> ToolDef | None:
        for tool in self.tools:
            if tool.name == name:
                return tool
        return None

    def find_intent(self, domain: str, intent: str) -> tuple[str, IntentDef] | None:
        """在启用的 task 类型 Agent 中查找能力，返回 (agent_name, intent_def)。"""
        for agent in self.enabled_agents():
            for domain_def in agent.capabilities:
                if domain_def.domain != domain:
                    continue
                intent_def = domain_def.intent_map().get(intent)
                if intent_def is not None:
                    return agent.name, intent_def
        return None

    def find_intent_in_agent(
        self, agent_name: str, domain: str, intent: str
    ) -> IntentDef | None:
        agent = self.agent_by_name(agent_name)
        if agent is None:
            return None
        for domain_def in agent.capabilities:
            if domain_def.domain == domain:
                return domain_def.intent_map().get(intent)
        return None

    def capabilities_summary(self, agent_name: str | None = None) -> list[dict]:
        """给 Router / Agent 提示用的能力摘要。"""
        result: list[dict] = []
        for agent in self.enabled_agents():
            if agent_name and agent.name != agent_name:
                continue
            for domain_def in agent.capabilities:
                for intent_def in domain_def.intents:
                    result.append(
                        {
                            "agent": agent.name,
                            "domain": domain_def.domain,
                            "intent": intent_def.intent,
                            "description": intent_def.description,
                            "slots": [
                                {
                                    "name": slot.name,
                                    "type": slot.type,
                                    "required": slot.required,
                                    "unit": slot.unit,
                                    "min": slot.min,
                                    "max": slot.max,
                                    "values": slot.values,
                                }
                                for slot in intent_def.slots
                            ],
                            "risk": intent_def.risk,
                        }
                    )
        return result


@dataclass
class IntentLocation:
    agent_name: str
    domain: str
    intent: IntentDef


def parse_emergency_intent(text: str) -> tuple[str, str] | None:
    if not text or "." not in text:
        return None
    domain, intent = text.split(".", 1)
    domain = domain.strip()
    intent = intent.strip()
    if not domain or not intent:
        return None
    return domain, intent


def validate_profile(profile: Profile, filename_stem: str, registered_types: set[str]) -> None:
    """按需求文档 6.7 校验 profile，失败抛 ProfileError。"""
    errors: list[str] = []

    def err(message: str) -> None:
        errors.append(message)

    if not ROBOT_TYPE_RE.match(profile.robot_type):
        err(f"robot_type 不合法: {profile.robot_type}")
    if profile.robot_type != filename_stem:
        err(f"robot_type({profile.robot_type}) 必须与文件名({filename_stem}.yaml)一致")

    # Agent 唯一性与类型
    names: set[str] = set()
    for agent in profile.agents:
        if agent.name in names:
            err(f"agent 名称重复: {agent.name}")
        names.add(agent.name)
        if agent.type not in registered_types:
            err(f"agent {agent.name} 的 type={agent.type} 未注册")

    enabled = profile.enabled_agents()
    if not any(agent.type == "chat" for agent in enabled):
        err("至少需要一个启用状态的 chat Agent")

    # 工具引用
    for agent in enabled:
        for tool_name in agent.tools:
            tool = profile.tool_def(tool_name)
            if tool is None:
                err(f"agent {agent.name} 引用了未注册的工具 {tool_name}")
            elif not tool.enabled:
                err(f"agent {agent.name} 引用了已禁用的工具 {tool_name}")

    # 能力唯一性 + slot 校验
    seen_capabilities: dict[tuple[str, str], str] = {}
    for agent in enabled:
        for domain_def in agent.capabilities:
            if not domain_def.intents:
                err(f"agent {agent.name} 的 domain {domain_def.domain} 没有 intent")
            for intent_def in domain_def.intents:
                key = (domain_def.domain, intent_def.intent)
                if key in seen_capabilities:
                    err(
                        f"能力 {domain_def.domain}.{intent_def.intent} 同时属于 "
                        f"{seen_capabilities[key]} 与 {agent.name}"
                    )
                seen_capabilities[key] = agent.name

                if intent_def.timeout_ms <= 0:
                    err(f"{domain_def.domain}.{intent_def.intent} 的 timeout_ms 必须为正")
                slot_names = set()
                for slot in intent_def.slots:
                    if slot.name in slot_names:
                        err(f"{domain_def.domain}.{intent_def.intent} slot 重复: {slot.name}")
                    slot_names.add(slot.name)
                    if slot.type == "enum" and not slot.values:
                        err(f"{domain_def.domain}.{intent_def.intent}.{slot.name} 枚举缺少 values")
                    if slot.type == "number" and slot.min is not None and slot.max is not None:
                        if slot.min > slot.max:
                            err(f"{domain_def.domain}.{intent_def.intent}.{slot.name} min > max")
                if intent_def.nlg_template:
                    placeholders = set(PLACEHOLDER_RE.findall(intent_def.nlg_template))
                    missing = placeholders - slot_names
                    if missing:
                        err(
                            f"{domain_def.domain}.{intent_def.intent} 的 nlg_template "
                            f"引用了未声明 slot: {sorted(missing)}"
                        )
                    claimed = [
                        word
                        for word in ("完成", "成功", "失败", "已停", "已暂停", "已取消", "已到达")
                        if word in intent_def.nlg_template
                    ]
                    if claimed:
                        err(
                            f"{domain_def.domain}.{intent_def.intent} 的 nlg_template "
                            f"只能是执行前垫词，不得断言执行结果: {claimed}"
                        )
                if intent_def.intent == "navigate":
                    groups = [
                        {"place"},
                        {"distance", "direction"},
                        {"x", "y"},
                    ]
                    if not any(group <= slot_names for group in groups):
                        err(
                            f"{domain_def.domain}.navigate 必须至少声明一组参数: "
                            "place / distance+direction / x+y"
                        )

    # 急停意图
    emergency = parse_emergency_intent(profile.safety.emergency_stop_intent)
    if emergency is None:
        err("safety.emergency_stop_intent 必须形如 domain.intent")
    else:
        domain, intent = emergency
        found = profile.find_intent(domain, intent)
        if found is None:
            err(f"急停意图 {profile.safety.emergency_stop_intent} 不在任何启用 task Agent 中")
        else:
            agent_name, _ = found
            agent = profile.agent_by_name(agent_name)
            if agent is None or agent.type != "task":
                err("急停意图必须由 task 类型 Agent 声明")

    if profile.safety.max_steps_per_task <= 0:
        err("safety.max_steps_per_task 必须为正整数")

    if errors:
        raise ProfileError("; ".join(errors))
