"""向量检索抽象：Chroma（优先）与 SQLite 兜底。"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

import numpy as np

from app.config import Settings
from app.db.database import Database
from app.utils import json_dumps, json_loads

logger = logging.getLogger(__name__)


class VectorStore(Protocol):
    backend: str

    async def upsert(self, memory_id: str, user_id: str, embedding: list[float]) -> None: ...
    async def delete(self, memory_id: str) -> None: ...
    async def delete_user(self, user_id: str) -> None: ...
    async def query(
        self, user_id: str, embedding: list[float], top_k: int
    ) -> list[tuple[str, float]]: ...
    async def close(self) -> None: ...


def _normalize(vector: list[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


class SqliteVectorStore:
    backend = "sqlite"

    def __init__(self, db: Database):
        self.db = db

    async def upsert(self, memory_id: str, user_id: str, embedding: list[float]) -> None:
        await self.db.execute(
            "INSERT OR REPLACE INTO memory_vectors (memory_id, user_id, embedding, created_at) "
            "VALUES (?, ?, ?, strftime('%s','now'))",
            (memory_id, user_id, json_dumps(embedding)),
        )

    async def delete(self, memory_id: str) -> None:
        await self.db.execute("DELETE FROM memory_vectors WHERE memory_id = ?", (memory_id,))

    async def delete_user(self, user_id: str) -> None:
        await self.db.execute("DELETE FROM memory_vectors WHERE user_id = ?", (user_id,))

    async def query(
        self, user_id: str, embedding: list[float], top_k: int
    ) -> list[tuple[str, float]]:
        rows = await self.db.fetchall(
            "SELECT memory_id, embedding FROM memory_vectors WHERE user_id = ?", (user_id,)
        )
        if not rows:
            return []
        query = _normalize(embedding)
        scored: list[tuple[str, float]] = []
        for row in rows:
            vector = json_loads(row["embedding"], [])
            if not vector:
                continue
            candidate = _normalize(vector)
            if candidate.shape != query.shape:
                continue
            score = float(np.dot(query, candidate))
            scored.append((row["memory_id"], score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def close(self) -> None:
        return None


class ChromaVectorStore:
    backend = "chroma"

    def __init__(self, path: str, collection: str = "long_term_memories"):
        import chromadb

        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    async def upsert(self, memory_id: str, user_id: str, embedding: list[float]) -> None:
        await asyncio.to_thread(
            self.collection.upsert,
            ids=[memory_id],
            embeddings=[embedding],
            metadatas=[{"user_id": user_id}],
        )

    async def delete(self, memory_id: str) -> None:
        await asyncio.to_thread(self.collection.delete, ids=[memory_id])

    async def delete_user(self, user_id: str) -> None:
        await asyncio.to_thread(self.collection.delete, where={"user_id": user_id})

    async def query(
        self, user_id: str, embedding: list[float], top_k: int
    ) -> list[tuple[str, float]]:
        def _run() -> list[tuple[str, float]]:
            result: dict[str, Any] = self.collection.query(
                query_embeddings=[embedding],
                n_results=max(1, top_k),
                where={"user_id": user_id},
            )
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            return [(mid, 1.0 - float(dist)) for mid, dist in zip(ids, distances)]

        return await asyncio.to_thread(_run)

    async def close(self) -> None:
        return None


def create_vector_store(settings: Settings, db: Database) -> VectorStore:
    backend = settings.vector_backend.lower()
    if backend in {"auto", "chroma"}:
        try:
            store = ChromaVectorStore(str(settings.chroma_dir))
            logger.info("向量库使用 Chroma: %s", settings.chroma_dir)
            return store
        except Exception as exc:
            if backend == "chroma":
                raise
            logger.warning("Chroma 不可用，回退 SQLite 向量检索: %s", exc)
    logger.info("向量库使用 SQLite 兜底实现")
    return SqliteVectorStore(db)
