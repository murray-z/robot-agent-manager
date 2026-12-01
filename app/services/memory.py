"""长短期记忆服务：抽取、检索、去重、冲突处理与管理。"""
from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

from app.config import Settings
from app.db.database import Database
from app.services.llm import LLMClient
from app.services.vector import VectorStore
from app.utils import digest, json_dumps, new_id, now_ts

logger = logging.getLogger(__name__)

VALID_TYPES = {"preference", "habit", "fact", "other"}


class MemoryService:
    def __init__(
        self,
        db: Database,
        vector: VectorStore,
        llm: LLMClient,
        settings: Settings,
    ):
        self.db = db
        self.vector = vector
        self.llm = llm
        self.settings = settings
        self._summary_tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    async def recall(self, user_id: str, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.settings.memory_top_k
        candidates: list[tuple[str, float]] = []
        query = (query or "").strip()
        if query:
            try:
                embedding = (await self.llm.embed([query]))[0]
                candidates = await self.vector.query(
                    user_id, embedding, max(k * self.settings.memory_recall_factor, k)
                )
            except Exception as exc:  # 向量不可用时降级
                logger.warning("记忆向量召回失败，降级为时间排序: %s", exc)
        rows: list[dict] = []
        if candidates:
            ids = [memory_id for memory_id, _ in candidates]
            placeholders = ",".join(["?"] * len(ids))
            rows = await self.db.fetchall(
                f"SELECT * FROM long_term_memories WHERE memory_id IN ({placeholders}) "
                "AND status = 'active'",
                tuple(ids),
            )
            by_id = {row["memory_id"]: row for row in rows}
            scored: list[tuple[float, dict]] = []
            half_life = max(self.settings.memory_half_life_days, 1.0)
            for memory_id, similarity in candidates:
                row = by_id.get(memory_id)
                if row is None:
                    continue
                days = max((now_ts() - float(row["created_at"])) / 86400.0, 0.0)
                recency = math.exp(-days / half_life)
                score = 0.8 * float(similarity) + 0.2 * recency + 0.01 * float(row["weight"] or 0)
                scored.append((score, row))
            scored.sort(key=lambda item: item[0], reverse=True)
            rows = [row for _, row in scored[:k]]
        if not rows:
            rows = await self.db.fetchall(
                "SELECT * FROM long_term_memories WHERE user_id = ? AND status = 'active' "
                "ORDER BY created_at DESC LIMIT ?",
                (user_id, k),
            )
        return [self._public(row) for row in rows]

    def _public(self, row: dict) -> dict:
        return {
            "memory_id": row["memory_id"],
            "type": row["type"],
            "key": row.get("key"),
            "value": row.get("value"),
            "content": row["content"],
            "confidence": row.get("confidence"),
            "weight": row.get("weight"),
            "created_at": row.get("created_at"),
        }

    async def get_key_value(self, user_id: str, key: str) -> str | None:
        row = await self.db.fetchone(
            "SELECT value FROM long_term_memories WHERE user_id = ? AND key = ? "
            "AND status = 'active' ORDER BY created_at DESC LIMIT 1",
            (user_id, key),
        )
        return row["value"] if row else None

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    async def add_memory(
        self,
        user_id: str,
        content: str,
        type_: str = "other",
        key: str | None = None,
        value: str | None = None,
        confidence: float = 0.7,
        weight: float = 0.5,
        session_id: str | None = None,
        source_message_ids: list[str] | None = None,
        resolve_conflict: bool = True,
    ) -> str | None:
        content = (content or "").strip()
        if not content:
            return None
        if confidence < self.settings.memory_min_confidence:
            logger.info("记忆置信度 %.2f 低于阈值，丢弃: %s", confidence, digest(content))
            return None
        if type_ not in VALID_TYPES:
            type_ = "other"

        embedding: list[float] | None = None
        try:
            embedding = (await self.llm.embed([content]))[0]
        except Exception as exc:
            logger.warning("记忆向量化失败: %s", exc)

        # 同一 key 只保留一条 active
        if key:
            await self.db.execute(
                "UPDATE long_term_memories SET status='superseded', updated_at=? "
                "WHERE user_id=? AND key=? AND status='active'",
                (now_ts(), user_id, key),
            )

        incoming = content
        if embedding and resolve_conflict:
            incoming = await self._resolve_conflict(
                user_id, content, embedding, key, session_id
            )

        memory_id = new_id("mem")
        timestamp = now_ts()
        await self.db.insert(
            "long_term_memories",
            {
                "memory_id": memory_id,
                "user_id": user_id,
                "type": type_,
                "key": key,
                "value": value,
                "content": incoming,
                "confidence": confidence,
                "weight": weight,
                "source_session_id": session_id,
                "source_message_ids": json_dumps(source_message_ids or []),
                "status": "active",
                "created_at": timestamp,
                "updated_at": timestamp,
            },
        )
        if embedding:
            try:
                await self.vector.upsert(memory_id, user_id, embedding)
            except Exception as exc:
                logger.warning("记忆写入向量库失败: %s", exc)
        await self._warn_if_many(user_id)
        return memory_id

    async def _resolve_conflict(
        self,
        user_id: str,
        content: str,
        embedding: list[float],
        key: str | None,
        session_id: str | None,
    ) -> str:
        """对高度相似的旧记忆做覆盖/合并/保留判定。"""
        try:
            top = await self.vector.query(user_id, embedding, 1)
        except Exception:
            return content
        if not top:
            return content
        memory_id, similarity = top[0]
        if similarity < self.settings.memory_dedupe_threshold:
            return content
        if key:
            # 结构化 key 已在上面整体覆盖
            return content
        row = await self.db.fetchone(
            "SELECT memory_id, content FROM long_term_memories WHERE memory_id = ? "
            "AND status = 'active'",
            (memory_id,),
        )
        if row is None:
            return content
        try:
            decision = await self.llm.chat_json(
                [
                    {
                        "role": "user",
                        "content": (
                            "用户在机器人长期记忆中已有条目，请判断新条目应如何处理。\n"
                            f"旧条目：{row['content']}\n新条目：{content}\n"
                            '只输出 JSON：{"action":"overwrite|merge|keep","content":"合并后的内容"}'
                        ),
                    }
                ],
                purpose="memory_conflict",
                meta={"old": row["content"], "new": content, "session_id": session_id},
            )
        except Exception as exc:
            logger.warning("记忆冲突判定失败，保留新条目: %s", exc)
            return content
        action = str(decision.get("action") or "keep")
        if action == "overwrite":
            await self.db.execute(
                "UPDATE long_term_memories SET status='superseded', updated_at=? WHERE memory_id=?",
                (now_ts(), memory_id),
            )
            return content
        if action == "merge":
            merged = str(decision.get("content") or "").strip() or content
            await self.db.execute(
                "UPDATE long_term_memories SET status='superseded', updated_at=? WHERE memory_id=?",
                (now_ts(), memory_id),
            )
            return merged
        return content

    async def _warn_if_many(self, user_id: str) -> None:
        row = await self.db.fetchone(
            "SELECT COUNT(*) AS total FROM long_term_memories WHERE user_id=? AND status='active'",
            (user_id,),
        )
        total = int(row["total"]) if row else 0
        if total > self.settings.memory_warn_count:
            logger.warning("用户 %s 长期记忆已达 %d 条，超过告警阈值", user_id, total)

    # ------------------------------------------------------------------
    # 管理
    # ------------------------------------------------------------------
    async def list_memories(
        self, user_id: str, limit: int = 20, offset: int = 0, include_superseded: bool = False
    ) -> list[dict]:
        where = "user_id = ?" if include_superseded else "user_id = ? AND status = 'active'"
        rows = await self.db.fetchall(
            f"SELECT * FROM long_term_memories WHERE {where} ORDER BY created_at DESC "
            "LIMIT ? OFFSET ?",
            (user_id, limit, offset),
        )
        return [
            {
                **self._public(row),
                "status": row["status"],
                "source_session_id": row.get("source_session_id"),
                "updated_at": row.get("updated_at"),
            }
            for row in rows
        ]

    async def count(self, user_id: str) -> int:
        row = await self.db.fetchone(
            "SELECT COUNT(*) AS total FROM long_term_memories WHERE user_id=? AND status='active'",
            (user_id,),
        )
        return int(row["total"]) if row else 0

    async def delete(self, user_id: str, memory_id: str) -> bool:
        row = await self.db.fetchone(
            "SELECT memory_id FROM long_term_memories WHERE memory_id=? AND user_id=?",
            (memory_id, user_id),
        )
        if row is None:
            return False
        await self.db.execute(
            "UPDATE long_term_memories SET status='superseded', updated_at=? WHERE memory_id=?",
            (now_ts(), memory_id),
        )
        try:
            await self.vector.delete(memory_id)
        except Exception as exc:
            logger.warning("删除记忆向量失败: %s", exc)
        return True

    async def clear_by_session(self, user_id: str, session_id: str) -> int:
        rows = await self.db.fetchall(
            "SELECT memory_id FROM long_term_memories WHERE user_id=? AND source_session_id=? "
            "AND status='active'",
            (user_id, session_id),
        )
        for row in rows:
            await self.delete(user_id, row["memory_id"])
        return len(rows)

    async def clear_all(self, user_id: str) -> int:
        rows = await self.db.fetchall(
            "SELECT memory_id FROM long_term_memories WHERE user_id=? AND status='active'",
            (user_id,),
        )
        await self.db.execute(
            "UPDATE long_term_memories SET status='superseded', updated_at=? "
            "WHERE user_id=? AND status='active'",
            (now_ts(), user_id),
        )
        try:
            await self.vector.delete_user(user_id)
        except Exception as exc:
            logger.warning("清空记忆向量失败: %s", exc)
        return len(rows)

    async def latest_in_session(self, user_id: str, session_id: str) -> dict | None:
        row = await self.db.fetchone(
            "SELECT * FROM long_term_memories WHERE user_id=? AND source_session_id=? "
            "AND status='active' ORDER BY created_at DESC LIMIT 1",
            (user_id, session_id),
        )
        return self._public(row) if row else None

    # ------------------------------------------------------------------
    # 轮次计数与总结
    # ------------------------------------------------------------------
    async def increment_turn(self, user_id: str) -> dict:
        timestamp = now_ts()
        await self.db.execute(
            "INSERT INTO user_stats (user_id, turn_count, last_summary_turn, updated_at) "
            "VALUES (?, 1, 0, ?) ON CONFLICT(user_id) DO UPDATE SET "
            "turn_count = turn_count + 1, updated_at = excluded.updated_at",
            (user_id, timestamp),
        )
        row = await self.db.fetchone("SELECT * FROM user_stats WHERE user_id=?", (user_id,))
        return row or {
            "user_id": user_id,
            "turn_count": 1,
            "last_summary_turn": 0,
            "last_summary_at": None,
        }

    async def after_turn(self, user_id: str, session_id: str) -> None:
        """记录一轮对话；满足阈值时异步触发记忆总结。"""
        stats = await self.increment_turn(user_id)
        due = int(stats["turn_count"]) - int(stats["last_summary_turn"]) >= self.settings.memory_summary_every
        if not due:
            return
        if any(not task.done() for task in self._summary_tasks):
            return
        # 先占位，避免并发重复总结
        since = float(stats.get("last_summary_at") or 0)
        await self.db.execute(
            "UPDATE user_stats SET last_summary_turn=?, last_summary_at=?, updated_at=? "
            "WHERE user_id=?",
            (stats["turn_count"], now_ts(), now_ts(), user_id),
        )
        task = asyncio.create_task(self._summarize(user_id, session_id, since))
        self._summary_tasks.add(task)
        task.add_done_callback(self._summary_tasks.discard)

    async def _summarize(self, user_id: str, session_id: str, since: float = 0.0) -> None:
        messages = await self.db.fetchall(
            "SELECT role, content FROM messages WHERE session_id=? AND created_at>? "
            "AND role IN ('user','assistant') AND (source IS NULL OR source='chat') "
            "ORDER BY created_at ASC LIMIT 200",
            (session_id, since),
        )
        if len(messages) < 2:
            return
        conversation = "\n".join(
            f"{'用户' if message['role'] == 'user' else '助手'}：{message['content']}"
            for message in messages
            if message.get("content")
        )
        prompt = (
            "请从下面的对话中总结用户的长期偏好、习惯与稳定事实。只输出 JSON："
            '{"memories":[{"type":"preference|habit|fact|other","content":"...",'
            '"key":"可选英文键","value":"可选值","confidence":0.8}]}。'
            "没有值得记住的内容时返回 {\"memories\":[]}。\n\n" + conversation
        )
        try:
            result = await self.llm.chat_json(
                [{"role": "user", "content": prompt}],
                purpose="memory_summary",
                meta={"user_id": user_id, "session_id": session_id, "messages": messages},
            )
        except Exception as exc:
            logger.warning("记忆总结调用失败: %s", exc)
            return
        entries = result.get("memories") if isinstance(result, dict) else None
        if not isinstance(entries, list):
            return
        for entry in entries[:10]:
            if not isinstance(entry, dict):
                continue
            await self.add_memory(
                user_id=user_id,
                content=str(entry.get("content") or ""),
                type_=str(entry.get("type") or "other"),
                key=entry.get("key") or None,
                value=str(entry["value"]) if entry.get("value") is not None else None,
                confidence=float(entry.get("confidence") or 0.7),
                session_id=session_id,
            )

    async def clear_vectors(self, user_id: str) -> None:
        try:
            await self.vector.delete_user(user_id)
        except Exception as exc:
            logger.warning("清理向量失败: %s", exc)
