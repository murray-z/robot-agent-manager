"""任务草稿的校验、参数归一化与垫句生成。"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.profiles.schema import IntentDef, Profile, SlotDef
from app.utils import normalize_quantity

logger = logging.getLogger(__name__)

NAVIGATE_GROUPS = ({"place"}, {"distance", "direction"}, {"x", "y"})


@dataclass
class TaskDraftResult:
    ok: bool
    mode: str = "serial"
    steps: list[dict[str, Any]] = field(default_factory=list)
    message: str | None = None
    error_kind: str | None = None  # unsupported / clarify / invalid
    pending: dict[str, Any] | None = None


def normalize_slots(
    intent_def: IntentDef, raw_slots: dict[str, Any]
) -> tuple[dict[str, Any], list[str], list[str]]:
    """按 slot 定义归一化参数，返回 (slots, 缺失, 错误)。"""
    raw_slots = raw_slots or {}
    slot_map = intent_def.slot_map()
    normalized: dict[str, Any] = {}
    missing: list[str] = []
    errors: list[str] = []

    for name, value in raw_slots.items():
        if name == "nlg":
            continue
        if name not in slot_map:
            logger.info("丢弃未声明的 slot: %s.%s", intent_def.intent, name)
            continue
        slot = slot_map[name]
        if value is None or value == "":
            continue
        if slot.type == "number":
            number = normalize_quantity(value, slot.unit)
            if number is None:
                errors.append(f"{name} 不是有效数字")
                continue
            if slot.min is not None and number < slot.min:
                errors.append(f"{name} 不能小于 {_fmt(slot.min)}{slot.unit or ''}")
                continue
            if slot.max is not None and number > slot.max:
                errors.append(f"{name} 不能大于 {_fmt(slot.max)}{slot.unit or ''}")
                continue
            normalized[name] = _fmt(number)
        elif slot.type == "enum":
            text = str(value)
            if slot.values and text not in slot.values:
                errors.append(f"{name} 只能是 {slot.values} 之一")
                continue
            normalized[name] = text
        elif slot.type == "boolean":
            normalized[name] = bool(value)
        else:
            normalized[name] = str(value)

    for slot in intent_def.slots:
        if slot.required and slot.name not in normalized:
            missing.append(slot.name)

    if intent_def.intent == "navigate":
        provided = {slot.name for slot in intent_def.slots if slot.name in normalized}
        if not any(group <= provided for group in NAVIGATE_GROUPS):
            missing.append("place")
            errors.append("请告诉我目的地，或者距离和方向")

    return normalized, missing, errors


def _fmt(value: float) -> int | float:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def fill_nlg(intent_def: IntentDef, slots: dict[str, Any]) -> str | None:
    template = intent_def.nlg_template
    if not template:
        return None
    try:
        values = {key: slots.get(key) for key in re.findall(r"\{([a-zA-Z0-9_]+)\}", template)}
        if any(value is None for value in values.values()):
            return None
        return template.format(**values)
    except (KeyError, ValueError, IndexError):
        return None


def _slot_prompt(slot: SlotDef) -> str:
    if slot.type == "number":
        unit = slot.unit or ""
        return f"{slot.name}（{unit}）" if unit else slot.name
    return slot.name


def build_task_draft(
    profile: Profile, agent_name: str, raw_draft: dict[str, Any], query: str
) -> TaskDraftResult:
    """把 LLM 产出的 steps 校验成可下发任务。"""
    raw_steps = raw_draft.get("steps") if isinstance(raw_draft, dict) else None
    if not isinstance(raw_steps, list) or not raw_steps:
        return TaskDraftResult(
            ok=False,
            error_kind="unsupported",
            message="这个动作我暂时做不到，你可以让我前进、转向、导航或播放音乐。",
        )

    max_steps = profile.safety.max_steps_per_task
    if len(raw_steps) > max_steps:
        return TaskDraftResult(
            ok=False,
            error_kind="invalid",
            message=f"一次最多执行 {max_steps} 个动作，请拆成几句说。",
        )

    steps: list[dict[str, Any]] = []
    agent_def = profile.agent_by_name(agent_name)
    owned_domains = {domain.domain for domain in agent_def.capabilities} if agent_def else set()
    for raw_step in raw_steps:
        if not isinstance(raw_step, dict):
            continue
        domain = str(raw_step.get("domain") or "").strip()
        intent = str(raw_step.get("intent") or "").strip()
        intent_def = profile.find_intent_in_agent(agent_name, domain, intent)
        if intent_def is None:
            if domain not in owned_domains:
                # 路由把其他 Agent 的内容混进了本单元，忽略而不是让整个任务失败
                continue
            return TaskDraftResult(
                ok=False,
                error_kind="unsupported",
                message=f"我的机型暂时不支持「{domain}.{intent}」这个动作。",
            )
        slots, missing, errors = normalize_slots(intent_def, raw_step.get("slots") or {})
        if errors:
            return TaskDraftResult(
                ok=False,
                error_kind="clarify",
                message="；".join(errors) + "。",
                pending={
                    "mode": "serial",
                    "steps": [
                        {"domain": domain, "intent": intent, "slots": slots},
                    ],
                    "domain": domain,
                    "intent": intent,
                    "missing": missing,
                },
            )
        if missing:
            slot_def = intent_def.slot_map().get(missing[0])
            prompt = _slot_prompt(slot_def) if slot_def else missing[0]
            return TaskDraftResult(
                ok=False,
                error_kind="clarify",
                message=f"请问要{intent_def.description or intent}的{prompt}是多少？",
                pending={
                    "mode": "serial",
                    "steps": [
                        {"domain": domain, "intent": intent, "slots": slots},
                    ],
                    "domain": domain,
                    "intent": intent,
                    "missing": missing,
                },
            )
        nlg = fill_nlg(intent_def, slots)
        if nlg:
            slots["nlg"] = nlg
        position = len(steps) + 1
        steps.append(
            {
                "step_id": f"s{position}",
                "seq": position,
                "domain": domain,
                "intent": intent,
                "resource": intent_def.resource or domain,
                "slots": slots,
                "timeout_ms": intent_def.timeout_ms,
                "risk": intent_def.risk,
            }
        )

    if not steps:
        return TaskDraftResult(
            ok=False, error_kind="unsupported", message="我没听清要做什么，可以再说一次吗？"
        )

    mode = _decide_mode(profile, steps, str(raw_draft.get("mode") or "serial"))
    for step in steps:
        step.pop("risk", None)
    return TaskDraftResult(ok=True, mode=mode, steps=steps)


def _decide_mode(profile: Profile, steps: list[dict[str, Any]], requested: str) -> str:
    if requested != "parallel" or len(steps) <= 1:
        return "serial"
    allowed = set(profile.safety.parallel_allowed_domains)
    resources: set[str] = set()
    for step in steps:
        resource = str(step.get("resource") or step["domain"])
        if resource in resources:
            return "serial"
        resources.add(resource)
        if step.get("risk") == "high":
            return "serial"
    # 并行白名单外的 domain 最多只能有一个
    counts: dict[str, int] = {}
    for step in steps:
        if step["domain"] not in allowed:
            counts[step["domain"]] = counts.get(step["domain"], 0) + 1
    if any(count > 1 for count in counts.values()):
        return "serial"
    return "parallel"
