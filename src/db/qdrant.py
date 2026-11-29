"""
src/db/qdrant.py
Operaciones sobre la colección sciam_chunks en Qdrant.

Una cosa a tener en cuenta: los embedding_id que ya tienes en Qdrant son UUIDs generados por el chunker. El payload tiene article_id como keyword (string), no int — así que cuando hagas el vínculo PG↔Qdrant, el article_id en el payload es el articles.article_id (varchar), no el serial.
"""

import logging
from typing import Optional
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct, Filter, FieldCondition, MatchValue,
    QueryResponse, ScoredPoint,
)

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client singleton
# ---------------------------------------------------------------------------

_client: Optional[QdrantClient] = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        log.info("Qdrant client iniciado (%s:%s)", QDRANT_HOST, QDRANT_PORT)
    return _client


def close_client() -> None:
    global _client
    _client = None
    log.info("Qdrant client cerrado")


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def upsert_vector(embedding_id: str, vector: list[float], payload: dict) -> None:
    """
    Inserta o actualiza un punto.
    payload esperado: article_id, chunk_index, section, language
    """
    point = PointStruct(id=embedding_id, vector=vector, payload=payload)
    get_client().upsert(collection_name=QDRANT_COLLECTION, points=[point])


def upsert_vectors_bulk(points: list[dict]) -> int:
    """
    points: lista de dicts con keys: embedding_id, vector, payload
    Retorna: número de puntos enviados.
    """
    if not points:
        return 0
    structs = [
        PointStruct(id=p['embedding_id'], vector=p['vector'], payload=p['payload'])
        for p in points
    ]
    get_client().upsert(collection_name=QDRANT_COLLECTION, points=structs)
    return len(structs)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(
    vector: list[float],
    top_k: int = 5,
    language: Optional[str] = None,
    article_id: Optional[str] = None,
    score_threshold: Optional[float] = None,
) -> list[ScoredPoint]:
    conditions = []
    if language:
        conditions.append(FieldCondition(key="language", match=MatchValue(value=language)))
    if article_id:
        conditions.append(FieldCondition(key="article_id", match=MatchValue(value=article_id)))

    query_filter = Filter(must=conditions) if conditions else None

    response = get_client().query_points(
        collection_name=QDRANT_COLLECTION,
        query=vector,
        limit=top_k,
        query_filter=query_filter,
        score_threshold=score_threshold,
        with_payload=True,
    )
    return response.points  # list[ScoredPoint] — misma interfaz que antes

# ---------------------------------------------------------------------------
# Lookup / delete
# ---------------------------------------------------------------------------

def get_point(embedding_id: str) -> Optional[dict]:
    results = get_client().retrieve(
        collection_name=QDRANT_COLLECTION,
        ids=[embedding_id],
        with_payload=True,
        with_vectors=False,
    )
    return results[0] if results else None


def delete_points_for_article(article_id: str) -> None:
    """Elimina todos los chunks de un artículo (útil para reprocesar)."""
    get_client().delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=Filter(must=[
            FieldCondition(key="article_id", match=MatchValue(value=article_id))
        ]),
    )


# ---------------------------------------------------------------------------
# Stats / health
# ---------------------------------------------------------------------------

def collection_stats() -> dict:
    info = get_client().get_collection(QDRANT_COLLECTION)
    return {
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "status": info.status,
        "optimizer_status": str(info.optimizer_status),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import json
    print(json.dumps(collection_stats(), indent=2))
    close_client()
