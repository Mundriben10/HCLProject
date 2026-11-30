"""Local Qdrant storage and embedding helpers for report passages."""

from __future__ import annotations

import uuid
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from .settings import ROOT

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384
COLLECTION_NAME = "annual_report_chunks"
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", "./data/index/qdrant"))
if not QDRANT_PATH.is_absolute():
    QDRANT_PATH = ROOT / QDRANT_PATH


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(path=str(QDRANT_PATH))


def embed_passages(texts: list[str]) -> list[list[float]]:
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    return [vector.tolist() for vector in embedder.embed(texts)]


def replace_report_index(chunks: list[dict[str, Any]], batch_size: int = 64) -> int:
    """Create embeddings and replace the local report collection."""
    if not chunks:
        raise ValueError("No report text was extracted; there is nothing to index.")

    QDRANT_PATH.parent.mkdir(parents=True, exist_ok=True)
    client = get_qdrant_client()
    try:
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
        )

        embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = embedder.embed([chunk["text"] for chunk in batch])
            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["id"])),
                    vector=vector.tolist(),
                    payload=chunk,
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]
            client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    finally:
        client.close()
    return len(chunks)
