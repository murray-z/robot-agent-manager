"""协议错误码与异常。"""
from __future__ import annotations


class ErrorCode:
    AUTH_FAILED = "AUTH_FAILED"
    PROTOCOL_INVALID = "PROTOCOL_INVALID"
    VERSION_UNSUPPORTED = "VERSION_UNSUPPORTED"
    CONN_REPLACED = "CONN_REPLACED"
    SESSION_MISMATCH = "SESSION_MISMATCH"
    PROFILE_LOAD_FAILED = "PROFILE_LOAD_FAILED"
    TASK_NOT_FOUND = "TASK_NOT_FOUND"
    TASK_CONFLICT = "TASK_CONFLICT"
    TASK_ACK_TIMEOUT = "TASK_ACK_TIMEOUT"
    ROBOT_OFFLINE = "ROBOT_OFFLINE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ProtocolError(Exception):
    """协议层错误，携带 error code。"""

    def __init__(self, code: str, message: str, ref_msg_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.ref_msg_id = ref_msg_id
