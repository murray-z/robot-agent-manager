"""信封与数据模型校验。"""
from __future__ import annotations

import pytest

from tests.helpers import envelope
from app.protocol.envelope import build_envelope, parse_data, parse_envelope
from app.protocol.errors import ErrorCode, ProtocolError


def test_valid_envelope():
    env = parse_envelope(envelope("chat", "chat", {"query": "你好"}))
    assert env.kind == "chat" and env.type == "chat"
    data = parse_data(env)
    assert data.query == "你好"


def test_kind_type_mismatch_rejected():
    with pytest.raises(ProtocolError) as exc:
        parse_envelope(envelope("chat", "task", {}))
    assert exc.value.code == ErrorCode.PROTOCOL_INVALID


def test_unsupported_version():
    payload = envelope("system", "heartbeat", {})
    payload["version"] = "9.9"
    with pytest.raises(ProtocolError) as exc:
        parse_envelope(payload)
    assert exc.value.code == ErrorCode.VERSION_UNSUPPORTED


def test_invalid_data_rejected():
    env = parse_envelope(envelope("task", "task_status", {"task_id": "t"}))
    with pytest.raises(ProtocolError) as exc:
        parse_data(env)
    assert exc.value.code == ErrorCode.PROTOCOL_INVALID


def test_build_envelope_omits_empty_fields():
    payload = build_envelope("chat", "chat_end", {"message_id": "m", "content": "hi"})
    assert payload["kind"] == "chat" and payload["type"] == "chat_end"
    assert "turn_id" not in payload and "plan_id" not in payload
    assert payload["msg_id"] and payload["ts"] > 0
