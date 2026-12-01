"""profile 校验与回退。"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import yaml

from app.agents import registered_types
from app.profiles.manager import ProfileManager
from app.profiles.schema import ProfileError

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ROOT / "config" / "profiles"


def _default_data() -> dict:
    return yaml.safe_load((PROFILES / "default.yaml").read_text(encoding="utf-8"))


def _write(directory: Path, data: dict, name: str = "default") -> None:
    (directory / f"{name}.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def test_builtin_profiles_load():
    manager = ProfileManager(PROFILES, registered_types())
    manager.load_all()
    names = {item["robot_type"] for item in manager.list_profiles()}
    assert {"default", "wheeled_v1"} <= names
    loaded, source = manager.get("wheeled_v1")
    assert source == "exact" and loaded.profile.robot_type == "wheeled_v1"
    loaded, source = manager.get("unknown_type")
    assert source == "fallback" and loaded.profile.robot_type == "default"


def test_duplicate_capability_rejected(tmp_path: Path):
    data = _default_data()
    data["agents"].append(
        {
            "name": "control2",
            "type": "task",
            "enabled": True,
            "description": "重复能力",
            "capabilities": [
                {
                    "domain": "control",
                    "intents": [{"intent": "forward", "description": "重复", "slots": []}],
                }
            ],
        }
    )
    _write(tmp_path, data)
    manager = ProfileManager(tmp_path, registered_types())
    with pytest.raises(ProfileError) as exc:
        manager.load_all()
    assert "同时属于" in str(exc.value)


def test_invalid_nlg_placeholder_rejected(tmp_path: Path):
    data = _default_data()
    control = next(agent for agent in data["agents"] if agent["name"] == "control")
    forward = control["capabilities"][0]["intents"][0]
    forward["nlg_template"] = "好的，向前 {distance} 米，{unknown}"
    _write(tmp_path, data)
    with pytest.raises(ProfileError) as exc:
        ProfileManager(tmp_path, registered_types()).load_all()
    assert "nlg_template" in str(exc.value)


def test_missing_emergency_stop_rejected(tmp_path: Path):
    data = _default_data()
    data["safety"]["emergency_stop_intent"] = "control.fly"
    _write(tmp_path, data)
    with pytest.raises(ProfileError):
        ProfileManager(tmp_path, registered_types()).load_all()


def test_robot_type_must_match_filename(tmp_path: Path):
    _write(tmp_path, _default_data(), name="other")
    with pytest.raises(ProfileError) as exc:
        ProfileManager(tmp_path, registered_types()).load_all()
    assert "必须与文件名" in str(exc.value)


def test_missing_default_rejected(tmp_path: Path):
    shutil.copy(PROFILES / "wheeled_v1.yaml", tmp_path / "wheeled_v1.yaml")
    with pytest.raises(ProfileError) as exc:
        ProfileManager(tmp_path, registered_types()).load_all()
    assert "default.yaml" in str(exc.value)


def test_hot_reload_keeps_old_version_on_error(tmp_path: Path):
    shutil.copytree(PROFILES, tmp_path / "profiles")
    manager = ProfileManager(tmp_path / "profiles", registered_types())
    manager.load_all()
    data = _default_data()
    data["version"] = "1.0.1"
    _write(tmp_path / "profiles", data)
    loaded = manager.reload("default")
    assert loaded.version == "1.0.1"

    broken = copy.deepcopy(data)
    broken["safety"]["emergency_stop_intent"] = "control.fly"
    _write(tmp_path / "profiles", broken)
    with pytest.raises(ProfileError):
        manager.reload("default")
    loaded, _ = manager.get("default")
    assert loaded.version == "1.0.1"
    assert "default" in manager.errors

    reloaded = manager.rollback("default")
    assert reloaded.version == "1.0.0"
