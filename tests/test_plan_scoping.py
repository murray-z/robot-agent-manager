"""任务草稿校验：其他 Agent 的步骤应被忽略，而不是让整个任务失败。"""

from __future__ import annotations

from app.services.commands import build_task_draft


def _profile(server):
    loaded, _ = server.state.profiles.get("default")
    return loaded.profile


def test_foreign_domain_step_is_skipped(server):
    profile = _profile(server)
    result = build_task_draft(
        profile,
        "control",
        {
            "steps": [
                {"domain": "control", "intent": "forward", "slots": {"distance": 2}},
                {"domain": "weather", "intent": "query", "slots": {"city": "成都"}},
            ]
        },
        "前进2米，然后查成都天气",
    )
    assert result.ok
    assert [step["intent"] for step in result.steps] == ["forward"]
    assert result.steps[0]["step_id"] == "s1"


def test_unknown_intent_in_owned_domain_rejected(server):
    profile = _profile(server)
    result = build_task_draft(
        profile,
        "control",
        {"steps": [{"domain": "control", "intent": "fly", "slots": {}}]},
        "飞起来",
    )
    assert not result.ok
    assert result.error_kind == "unsupported"
    assert "control.fly" in (result.message or "")
