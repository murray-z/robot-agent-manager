"""管理接口、调试注入与热加载。"""
from __future__ import annotations

import httpx
import yaml


async def test_debug_page_and_pagination(server):
    async with httpx.AsyncClient(base_url=server.base_url) as client:
        page = await client.get("/")
        assert page.status_code == 200 and "调试台" in page.text
    data = await server.rest.get("/admin/profiles", params={"limit": 1, "offset": 0})
    assert data["limit"] == 1 and len(data["items"]) == 1 and data["total"] >= 2


async def test_rest_requires_admin_token(server):
    async with httpx.AsyncClient(base_url=server.base_url) as client:
        response = await client.get("/status")
        assert response.status_code == 401
        health = await client.get("/health")
        assert health.status_code == 200 and health.json()["ok"] is True


async def test_debug_chat_when_robot_offline(server):
    response = await server.rest.client.post("/debug/chat", json={"query": "你好"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "ROBOT_OFFLINE"


async def test_debug_chat_injects_when_online(server, robot):
    response = await server.rest.post("/debug/chat", json={"query": "你好"})
    assert response["accepted"] is True
    end = await robot.wait_chat_end()
    assert end["data"]["content"]


async def test_reload_and_reject_invalid(server):
    path = server.profiles_dir / "default.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["version"] = "1.0.1"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    result = await server.rest.post("/admin/profiles/default/reload")
    assert result["version"] == "1.0.1"

    broken = dict(data)
    broken["safety"] = dict(data["safety"])
    broken["safety"]["emergency_stop_intent"] = "control.fly"
    path.write_text(
        yaml.safe_dump(broken, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    response = await server.rest.client.post("/admin/profiles/default/reload")
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "PROFILE_LOAD_FAILED"

    profiles = await server.rest.get("/admin/profiles")
    item = next(p for p in profiles["items"] if p["robot_type"] == "default")
    assert item["version"] == "1.0.1"
    assert item["error"]


async def test_reload_takes_effect_for_new_tasks(server, robot):
    path = server.profiles_dir / "default.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["version"] = "1.0.2"
    for agent in data["agents"]:
        if agent["name"] == "control":
            forward = agent["capabilities"][0]["intents"][0]
            forward["slots"][0]["max"] = 3
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    await server.rest.post("/admin/profiles/default/reload")

    await robot.chat("前进10米")
    end = await robot.wait_chat_end()
    assert "不能大于" in end["data"]["content"]
    assert not any(m.get("type") == "task" for m in robot.history)


async def test_rollback(server, robot):
    path = server.profiles_dir / "wheeled_v1.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["version"] = "1.2.1"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    first = await server.rest.post("/admin/profiles/wheeled_v1/reload")
    assert first["version"] == "1.2.1"

    data["version"] = "1.2.2"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    second = await server.rest.post("/admin/profiles/wheeled_v1/reload")
    assert second["version"] == "1.2.2"

    rolled = await server.rest.post("/admin/profiles/wheeled_v1/rollback")
    assert rolled["version"] == "1.2.1"
