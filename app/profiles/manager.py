"""profile 加载、热加载与版本回滚。"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml
from pydantic import ValidationError

from app.profiles.schema import Profile, ProfileError, validate_profile

logger = logging.getLogger(__name__)

DEFAULT_PROFILE = "default"
MAX_VERSIONS = 5


@dataclass
class LoadedProfile:
    robot_type: str
    path: Path
    profile: Profile
    mtime: float
    loaded_at: float
    seq: int

    @property
    def version(self) -> str:
        return self.profile.version


@dataclass
class ProfileManager:
    profiles_dir: Path
    registered_types: set[str]
    _current: dict[str, LoadedProfile] = field(default_factory=dict)
    _history: dict[str, list[LoadedProfile]] = field(default_factory=dict)
    _errors: dict[str, str] = field(default_factory=dict)
    _seq: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    on_change: Callable[[str, LoadedProfile | None, str | None], None] | None = None

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------
    def load_all(self) -> None:
        """启动加载：任一文件非法直接失败。"""
        if not self.profiles_dir.exists():
            raise ProfileError(f"profile 目录不存在: {self.profiles_dir}")
        files = sorted(self.profiles_dir.glob("*.yaml"))
        if not files:
            raise ProfileError(f"profile 目录为空: {self.profiles_dir}")
        loaded: dict[str, LoadedProfile] = {}
        for path in files:
            stem = path.stem
            loaded[stem] = self._load_file(path, stem)
        if DEFAULT_PROFILE not in loaded:
            raise ProfileError("缺少回退配置 default.yaml")
        with self._lock:
            self._current = loaded
            self._history = {name: [item] for name, item in loaded.items()}
            self._errors.clear()
        logger.info("已加载 %d 个能力配置: %s", len(loaded), ", ".join(sorted(loaded)))

    def _load_file(self, path: Path, stem: str) -> LoadedProfile:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ProfileError(f"读取 {path.name} 失败: {exc}") from exc
        try:
            data = yaml.safe_load(raw) or {}
        except yaml.YAMLError as exc:
            raise ProfileError(f"{path.name} YAML 解析失败: {exc}") from exc
        try:
            profile = Profile.model_validate(data)
        except ValidationError as exc:
            first = exc.errors()[:3]
            raise ProfileError(f"{path.name} 字段校验失败: {first}") from exc
        validate_profile(profile, stem, self.registered_types)
        stat = path.stat()
        with self._lock:
            self._seq += 1
            seq = self._seq
        return LoadedProfile(
            robot_type=stem,
            path=path,
            profile=profile,
            mtime=stat.st_mtime,
            loaded_at=time.time(),
            seq=seq,
        )

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get(self, robot_type: str | None) -> tuple[LoadedProfile, str]:
        """按 robot_type 选配置；未注册回退 default。返回 (profile, exact|fallback)。"""
        with self._lock:
            if robot_type and robot_type in self._current:
                return self._current[robot_type], "exact"
            default = self._current.get(DEFAULT_PROFILE)
            if default is None:
                raise ProfileError("default.yaml 未加载")
            return default, "fallback"

    def current(self, robot_type: str) -> LoadedProfile | None:
        with self._lock:
            return self._current.get(robot_type)

    def list_profiles(self) -> list[dict]:
        with self._lock:
            items = []
            for name, loaded in sorted(self._current.items()):
                history = self._history.get(name, [])
                items.append(
                    {
                        "robot_type": name,
                        "name": loaded.profile.name,
                        "version": loaded.profile.version,
                        "file": loaded.path.name,
                        "mtime": loaded.mtime,
                        "loaded_at": loaded.loaded_at,
                        "versions": len(history),
                        "error": self._errors.get(name),
                        "agents": [agent.name for agent in loaded.profile.enabled_agents()],
                    }
                )
            for name, error in sorted(self._errors.items()):
                if name not in self._current:
                    items.append(
                        {
                            "robot_type": name,
                            "version": None,
                            "error": error,
                            "agents": [],
                        }
                    )
            return items

    @property
    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    # ------------------------------------------------------------------
    # 热加载 / 回滚
    # ------------------------------------------------------------------
    def reload(self, robot_type: str) -> LoadedProfile:
        path = self.profiles_dir / f"{robot_type}.yaml"
        if not path.exists():
            raise ProfileError(f"配置文件不存在: {path.name}")
        try:
            loaded = self._load_file(path, robot_type)
        except ProfileError as exc:
            with self._lock:
                self._errors[robot_type] = str(exc)
            self._notify(robot_type, None, str(exc))
            logger.error("配置 %s 热加载失败，保留旧版本: %s", robot_type, exc)
            raise
        with self._lock:
            history = self._history.setdefault(robot_type, [])
            if history and history[-1].seq == loaded.seq:
                history.pop()
            history.append(loaded)
            del history[:-MAX_VERSIONS]
            self._current[robot_type] = loaded
            self._errors.pop(robot_type, None)
        self._notify(robot_type, loaded, None)
        logger.info("配置 %s 热加载成功，版本 %s", robot_type, loaded.version)
        return loaded

    def reload_all(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for path in sorted(self.profiles_dir.glob("*.yaml")):
            try:
                self.reload(path.stem)
            except ProfileError as exc:
                result[path.stem] = str(exc)
        return result

    def rollback(self, robot_type: str) -> LoadedProfile:
        with self._lock:
            history = self._history.get(robot_type, [])
            if len(history) < 2:
                raise ProfileError(f"{robot_type} 没有可回滚的历史版本")
            history.pop()
            previous = history[-1]
            self._current[robot_type] = previous
            self._errors.pop(robot_type, None)
        self._notify(robot_type, previous, None)
        logger.info("配置 %s 已回滚到版本 %s", robot_type, previous.version)
        return previous

    # ------------------------------------------------------------------
    # 文件监听
    # ------------------------------------------------------------------
    def start_watch(self) -> None:
        """watchdog 文件监听（非阻塞，失败仅告警）。"""
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except Exception as exc:  # pragma: no cover - 环境缺依赖时降级
            logger.warning("watchdog 不可用，跳过文件监听: %s", exc)
            return

        manager = self

        class _Handler(FileSystemEventHandler):
            def on_any_event(self, event):  # noqa: ANN001
                if event.is_directory:
                    return
                path = Path(getattr(event, "dest_path", "") or getattr(event, "src_path", ""))
                if path.suffix not in {".yaml", ".yml"}:
                    return
                stem = path.stem
                if event.event_type == "deleted":
                    logger.warning("配置文件被删除: %s", path.name)
                    return
                try:
                    manager.reload(stem)
                except ProfileError:
                    pass

        observer = Observer()
        observer.schedule(_Handler(), str(self.profiles_dir), recursive=False)
        observer.daemon = True
        observer.start()

    def _notify(self, robot_type: str, loaded: LoadedProfile | None, error: str | None) -> None:
        if self.on_change is None:
            return
        try:
            self.on_change(robot_type, loaded, error)
        except Exception:  # pragma: no cover
            logger.exception("profile 变更回调失败")
