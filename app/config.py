"""运行配置：统一从环境变量（含 .env）读取。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """极简 .env 解析，不覆盖已存在的环境变量。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # 服务
    host: str = "0.0.0.0"
    port: int = 8000
    server_version: str = "1.0.0"
    protocol_version: str = "1.0"

    # 鉴权
    robot_token: str = "robot-dev-token"
    admin_token: str = "admin-dev-token"
    allow_insecure_ws: bool = True

    # 目录
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    db_path: Path = BASE_DIR / "data" / "app.db"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    profiles_dir: Path = BASE_DIR / "config" / "profiles"
    static_dir: Path = BASE_DIR / "app" / "static"

    # LLM
    llm_provider: str = "dashscope"
    llm_model: str = "qwen-plus"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""
    llm_timeout: float = 30.0
    embedding_model: str = "text-embedding-v3"
    embedding_dims: int = 1024
    vector_backend: str = "auto"

    # 连接与任务
    heartbeat_interval: float = 15.0
    offline_timeout: float = 45.0
    session_idle: float = 30 * 60
    health_interval: float = 300.0
    health_battery_low: float = 20.0
    task_ack_timeout: float = 1.0
    task_ack_retries: int = 3
    control_ack_timeout: float = 0.5
    control_ack_retries: int = 3
    agent_timeout: float = 15.0
    step_fallback_grace: float = 30.0
    paused_max_seconds: float = 10 * 60
    interrupted_max_seconds: float = 10 * 60

    # 记忆
    short_term_turns: int = 20
    memory_summary_every: int = 10
    memory_top_k: int = 5
    memory_recall_factor: int = 2
    memory_dedupe_threshold: float = 0.9
    memory_min_confidence: float = 0.5
    memory_half_life_days: float = 30.0
    memory_warn_count: int = 500

    # 计划与待补全
    plan_max_units: int = 5
    pending_ttl: float = 120.0
    pending_turns: int = 3
    task_notice_mode: str = "llm"

    # 工具
    tool_timeout: float = 8.0
    tool_retries: int = 1
    tools_mode: str = "free"
    doubao_api_key: str = ""
    volcengine_search_url: str = "https://open.feedcoopapi.com/search_api/web_search"

    # 测试/调试
    debug_enabled: bool = True
    sim_speed: float = 1.0
    sweep_interval: float = 5.0
    watch_profiles: bool = True

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        load_env_file(env_file or BASE_DIR / ".env")
        data_dir = Path(_env_str("DATA_DIR", str(BASE_DIR / "data"))).expanduser()
        settings = cls(
            host=_env_str("HOST", "0.0.0.0"),
            port=_env_int("PORT", 8000),
            robot_token=_env_str("ROBOT_TOKEN", "robot-dev-token"),
            admin_token=_env_str("ADMIN_TOKEN", "admin-dev-token"),
            allow_insecure_ws=_env_bool("ALLOW_INSECURE_WS", True),
            data_dir=data_dir,
            db_path=Path(_env_str("DB_PATH", str(data_dir / "app.db"))),
            chroma_dir=Path(_env_str("CHROMA_DIR", str(data_dir / "chroma"))),
            profiles_dir=Path(_env_str("PROFILES_DIR", str(BASE_DIR / "config" / "profiles"))),
            static_dir=Path(_env_str("STATIC_DIR", str(BASE_DIR / "app" / "static"))),
            llm_provider=_env_str("LLM_PROVIDER", "dashscope"),
            llm_model=_env_str("LLM_MODEL", "qwen-plus"),
            llm_base_url=_env_str(
                "LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
            ),
            llm_api_key=_env_str("LLM_API_KEY", _env_str("DASHSCOPE_API_KEY", "")),
            llm_timeout=_env_float("LLM_TIMEOUT", 30.0),
            embedding_model=_env_str("EMBEDDING_MODEL", "text-embedding-v3"),
            embedding_dims=_env_int("EMBEDDING_DIMS", 1024),
            vector_backend=_env_str("VECTOR_BACKEND", "auto"),
            heartbeat_interval=_env_float("HEARTBEAT_INTERVAL", 15.0),
            offline_timeout=_env_float("OFFLINE_TIMEOUT", 45.0),
            session_idle=_env_float("SESSION_IDLE", 30 * 60),
            health_interval=_env_float("HEALTH_INTERVAL", 300.0),
            health_battery_low=_env_float("HEALTH_BATTERY_LOW", 20.0),
            task_ack_timeout=_env_float("TASK_ACK_TIMEOUT", 1.0),
            task_ack_retries=_env_int("TASK_ACK_RETRIES", 3),
            control_ack_timeout=_env_float("CONTROL_ACK_TIMEOUT", 0.5),
            control_ack_retries=_env_int("CONTROL_ACK_RETRIES", 3),
            agent_timeout=_env_float("AGENT_TIMEOUT", 15.0),
            step_fallback_grace=_env_float("STEP_FALLBACK_GRACE", 30.0),
            paused_max_seconds=_env_float("PAUSED_MAX_SECONDS", 600.0),
            interrupted_max_seconds=_env_float("INTERRUPTED_MAX_SECONDS", 600.0),
            short_term_turns=_env_int("SHORT_TERM_TURNS", 20),
            memory_summary_every=_env_int("MEMORY_SUMMARY_EVERY", 10),
            memory_top_k=_env_int("MEMORY_TOP_K", 5),
            memory_recall_factor=_env_int("MEMORY_RECALL_FACTOR", 2),
            memory_dedupe_threshold=_env_float("MEMORY_DEDUPE_THRESHOLD", 0.9),
            memory_min_confidence=_env_float("MEMORY_MIN_CONFIDENCE", 0.5),
            memory_half_life_days=_env_float("MEMORY_HALF_LIFE_DAYS", 30.0),
            memory_warn_count=_env_int("MEMORY_WARN_COUNT", 500),
            plan_max_units=_env_int("PLAN_MAX_UNITS", 5),
            pending_ttl=_env_float("PENDING_TTL", 120.0),
            pending_turns=_env_int("PENDING_TURNS", 3),
            task_notice_mode=_env_str("TASK_NOTICE_MODE", "llm"),
            tool_timeout=_env_float("TOOL_TIMEOUT", 8.0),
            tool_retries=_env_int("TOOL_RETRIES", 1),
            tools_mode=_env_str("TOOLS_MODE", "free"),
            doubao_api_key=_env_str("DOUBAO_API_KEY", ""),
            volcengine_search_url=_env_str(
                "VOLCENGINE_SEARCH_URL",
                "https://open.feedcoopapi.com/search_api/web_search",
            ),
            debug_enabled=_env_bool("DEBUG_ENABLED", True),
            sim_speed=_env_float("SIM_SPEED", 1.0),
            sweep_interval=_env_float("SWEEP_INTERVAL", 5.0),
            watch_profiles=_env_bool("WATCH_PROFILES", True),
        )
        settings.prepare_dirs()
        return settings

    def prepare_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
