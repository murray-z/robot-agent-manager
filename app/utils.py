"""通用工具：ID、时间、数值/单位归一化、文本处理。"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from typing import Any, Iterable


def now_ts() -> float:
    return time.time()


def now_ms() -> int:
    return int(time.time() * 1000)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def json_loads(value: Any, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def digest(text: str, limit: int = 80) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:limit]


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def split_sentences(text: str, chunk: int = 24) -> list[str]:
    """把整段文本切成适合流式播报的小块。"""
    if not text:
        return []
    parts = re.split(r"(?<=[，。！？；：!?;\n])", text)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        if not part:
            continue
        buf += part
        if len(buf) >= chunk:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks or [text]


_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn_to_number(text: str) -> float | None:
    """解析简单中文数字：十、十五、二十、九十二、一百二十。"""
    if not text:
        return None
    total = 0
    current = 0
    last_unit = 0
    for char in text:
        if char in _CN_DIGITS:
            current = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
            last_unit = unit
        elif char == "半":
            total += 0.5
        else:
            return None
    if current:
        total += current if last_unit == 0 or total == 0 else current
    return float(total) if total else None


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_number(value: Any) -> float | None:
    """从任意值中提取数字，支持中文数字与带单位字符串。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    match = _NUMBER_RE.search(text)
    if match:
        return float(match.group(0))
    # 中文数字
    cn_part = "".join(ch for ch in text if ch in _CN_DIGITS or ch in _CN_UNITS or ch == "半")
    if cn_part:
        return cn_to_number(cn_part)
    return None


_UNIT_FACTORS: dict[str, dict[str, float]] = {
    "m": {
        "米": 1.0,
        "m": 1.0,
        "公里": 1000.0,
        "km": 1000.0,
        "千米": 1000.0,
        "厘米": 0.01,
        "cm": 0.01,
    },
    "deg": {"度": 1.0, "°": 1.0, "deg": 1.0, "度角": 1.0},
    "s": {"秒": 1.0, "s": 1.0, "分钟": 60.0, "min": 60.0},
}


def normalize_quantity(value: Any, target_unit: str | None) -> float | None:
    """把带单位的数值归一化到目标单位（默认米 / 度）。"""
    if target_unit is None:
        return parse_number(value)
    text = str(value).strip() if not isinstance(value, (int, float)) else ""
    number = parse_number(value)
    if number is None:
        return None
    if isinstance(value, str):
        factors = _UNIT_FACTORS.get(target_unit, {})
        for alias, factor in sorted(factors.items(), key=lambda kv: -len(kv[0])):
            if alias and alias in text:
                return round(number * factor, 4)
    return number


def strip_punctuation(text: str) -> str:
    return re.sub(r"[\s，。！？、；：,.!?;:~～\"'“”‘’]+", "", text or "")


def is_affirmative(text: str) -> bool:
    cleaned = strip_punctuation(text)
    return cleaned in {"好", "好的", "可以", "行", "嗯", "是", "对", "重来", "重新", "再来一次", "要", "继续"}


def is_negative(text: str) -> bool:
    cleaned = strip_punctuation(text)
    return cleaned in {"不", "不要", "不用", "算了", "取消", "别", "不了", "否"}


def extract_json(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON 对象，容忍 Markdown 代码块与前后说明。"""
    if not text:
        return {}
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except ValueError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}
    return {}


def unique_preserve(items: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    result: list[Any] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result
