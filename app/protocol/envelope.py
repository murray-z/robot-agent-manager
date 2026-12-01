"""统一信封与上下行消息数据模型。"""
from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.protocol.errors import ErrorCode, ProtocolError

PROTOCOL_VERSION = "1.0"

Kind = Literal["chat", "task", "control", "state", "system"]

# kind -> 允许的 type 集合
KIND_TYPES: dict[str, set[str]] = {
    "chat": {"chat", "chat_delta", "chat_end"},
    "task": {"task", "task_ack", "task_status"},
    "control": {"task_control", "task_control_ack"},
    "state": {"robot_state", "robot_health", "state_sync"},
    "system": {
        "hello",
        "hello_ack",
        "heartbeat",
        "heartbeat_ack",
        "sync_request",
        "error",
    },
}

TERMINAL_TASK_STATUS = {"success", "failed", "cancelled", "timeout"}
TERMINAL_STEP_STATUS = {"success", "failed", "cancelled", "skipped", "timeout"}


class Envelope(BaseModel):
    """统一信封。"""

    model_config = ConfigDict(extra="allow")

    version: str = PROTOCOL_VERSION
    kind: str
    type: str
    msg_id: str
    turn_id: str | None = None
    plan_id: str | None = None
    unit_seq: int | None = None
    request_id: str | None = None
    ts: int = Field(default_factory=lambda: int(time.time() * 1000))
    data: dict[str, Any] = Field(default_factory=dict)


def parse_envelope(payload: Any) -> Envelope:
    """解析并校验信封；错误映射为协议错误码。"""
    if not isinstance(payload, dict):
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, "消息必须是 JSON 对象")
    try:
        env = Envelope.model_validate(payload)
    except ValidationError as exc:
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, f"信封字段不合法: {exc.errors()[:1]}") from exc
    if env.version != PROTOCOL_VERSION:
        raise ProtocolError(
            ErrorCode.VERSION_UNSUPPORTED, f"不支持的协议版本 {env.version}，当前 {PROTOCOL_VERSION}"
        )
    allowed = KIND_TYPES.get(env.kind)
    if allowed is None:
        raise ProtocolError(ErrorCode.PROTOCOL_INVALID, f"非法 kind={env.kind}")
    if env.type not in allowed:
        raise ProtocolError(
            ErrorCode.PROTOCOL_INVALID, f"kind={env.kind} 不支持 type={env.type}"
        )
    return env


def build_envelope(
    kind: str,
    type_: str,
    data: dict[str, Any],
    *,
    turn_id: str | None = None,
    plan_id: str | None = None,
    unit_seq: int | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造下行信封（dict，便于直接 JSON 序列化）。"""
    env = Envelope(
        version=PROTOCOL_VERSION,
        kind=kind,
        type=type_,
        msg_id=uuid.uuid4().hex,
        turn_id=turn_id,
        plan_id=plan_id,
        unit_seq=unit_seq,
        request_id=request_id,
        ts=int(time.time() * 1000),
        data=data,
    )
    payload = env.model_dump(exclude_none=True)
    # turn_id 为空时不带该字段
    return payload


# ---------------------------------------------------------------------------
# 上行 data 模型
# ---------------------------------------------------------------------------


class _DataModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class HelloData(_DataModel):
    robot_id: str
    robot_type: str = ""
    user_id: str
    token: str = ""
    client_version: str = ""


class ChatData(_DataModel):
    query: str
    session_id: str | None = None
    request_id: str | None = None


class TaskAckData(_DataModel):
    task_id: str
    result: Literal["ok", "duplicate", "failed"]
    error: str | None = None


class TaskStatusData(_DataModel):
    task_id: str
    step_id: str
    report_seq: int = 1
    status: Literal["running", "success", "failed", "paused", "cancelled", "timeout", "interrupted"]
    progress: float = 0.0
    info: str = ""
    error_code: str | None = None


class TaskControlAckData(_DataModel):
    task_id: str
    action: Literal["pause", "resume", "cancel"]
    result: Literal["ok", "failed"]
    error: str | None = None


class RobotStateData(_DataModel):
    pose: dict[str, float] = Field(default_factory=dict)
    battery: float = 100.0
    state: Literal["idle", "executing", "paused", "error"] = "idle"


class BatteryInfo(_DataModel):
    percent: float = Field(default=100.0, ge=0, le=100)
    charging: bool = False
    voltage: float | None = None


class HealthComponent(_DataModel):
    name: str
    status: Literal["ok", "degraded", "error"] = "ok"
    detail: str = ""


class HealthError(_DataModel):
    code: str
    message: str = ""


class RobotHealthData(_DataModel):
    """本体资源与健康状态（低频上报，独立于位姿与心跳）。"""

    reported_at: int | None = None
    battery: BatteryInfo = Field(default_factory=BatteryInfo)
    health: Literal["ok", "degraded", "error"] = "ok"
    components: list[HealthComponent] = Field(default_factory=list, max_length=16)
    resources: dict[str, float] = Field(default_factory=dict)
    errors: list[HealthError] = Field(default_factory=list, max_length=8)


class HeartbeatData(_DataModel):
    ts: int | None = None


class SyncRequestData(_DataModel):
    last_msg_id: str | None = None


DATA_MODELS = {
    "hello": HelloData,
    "chat": ChatData,
    "task_ack": TaskAckData,
    "task_status": TaskStatusData,
    "task_control_ack": TaskControlAckData,
    "robot_state": RobotStateData,
    "robot_health": RobotHealthData,
    "heartbeat": HeartbeatData,
    "sync_request": SyncRequestData,
}


def parse_data(env: Envelope) -> Any:
    """按 type 解析 data，失败抛 PROTOCOL_INVALID。"""
    model = DATA_MODELS.get(env.type)
    if model is None:
        return env.data
    try:
        return model.model_validate(env.data)
    except ValidationError as exc:
        raise ProtocolError(
            ErrorCode.PROTOCOL_INVALID,
            f"{env.type} 数据不合法: {exc.errors()[:1]}",
            ref_msg_id=env.msg_id,
        ) from exc
