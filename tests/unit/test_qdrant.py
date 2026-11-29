"""
tests/unit/test_qdrant.py

Tests unitarios para src/db/qdrant.py.
Usan mocks — no requieren Qdrant levantado.

Ejecutar:
    cd <repository root>
    source .venv/bin/activate
    python3 -m pytest tests/unit/test_qdrant.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import src.db.qdrant as qdrant_mod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_client():
    qdrant_mod._client = None
    yield
    qdrant_mod._client = None


@pytest.fixture
def mock_client():
    with patch("src.db.qdrant.QdrantClient") as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        yield mock_instance


# ---------------------------------------------------------------------------
# get_client
# ---------------------------------------------------------------------------

class TestGetClient:
    def test_crea_cliente_primera_vez(self, mock_client):
        client = qdrant_mod.get_client()
        assert client is not None

    def test_singleton(self, mock_client):
        c1 = qdrant_mod.get_client()
        c2 = qdrant_mod.get_client()
        assert c1 is c2

    def test_close_resetea_singleton(self, mock_client):
        qdrant_mod.get_client()
        qdrant_mod.close_client()
        assert qdrant_mod._client is None


# ---------------------------------------------------------------------------
# upsert_vector
# ---------------------------------------------------------------------------

class TestUpsertVector:
    def test_llama_upsert(self, mock_client):
        qdrant_mod._client = mock_client
        vector = [0.1] * 768

        qdrant_mod.upsert_vector("uuid-1", vector, {"article_id": "sciam_2012_01_test"})
        mock_client.upsert.assert_called_once()

        call_kwargs = mock_client.upsert.call_args
        assert call_kwargs[1]["collection_name"] == "sciam_chunks" or \
               call_kwargs[0][0] == "sciam_chunks"

    def test_punto_contiene_id_y_vector(self, mock_client):
        qdrant_mod._client = mock_client
        vector = [0.5] * 768

        qdrant_mod.upsert_vector("test-uuid", vector, {"article_id": "x"})
        points = mock_client.upsert.call_args[1].get("points") or \
                 mock_client.upsert.call_args[0][1]  # posicional fallback
        # Verificamos que se pasó exactamente 1 punto
        assert len(points) == 1
        assert points[0].id == "test-uuid"


# ---------------------------------------------------------------------------
# upsert_vectors_bulk
# ---------------------------------------------------------------------------

class TestUpsertVectorsBulk:
    def test_lista_vacia_retorna_cero(self):
        result = qdrant_mod.upsert_vectors_bulk([])
        assert result == 0

    def test_retorna_count_correcto(self, mock_client):
        qdrant_mod._client = mock_client
        points = [
            {"embedding_id": f"uuid-{i}", "vector": [0.1] * 768,
             "payload": {"article_id": "x"}}
            for i in range(5)
        ]
        result = qdrant_mod.upsert_vectors_bulk(points)
        assert result == 5
        mock_client.upsert.assert_called_once()


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

class TestSearch:
    def test_usa_query_points(self, mock_client):
        qdrant_mod._client = mock_client
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        result = qdrant_mod.search([0.1] * 768, top_k=5)
        mock_client.query_points.assert_called_once()
        assert result == []

    def test_retorna_points(self, mock_client):
        qdrant_mod._client = mock_client
        fake_point = MagicMock()
        fake_point.id = "uuid-1"
        fake_point.score = 0.95
        fake_point.payload = {"article_id": "sciam_2012_01_test", "chunk_index": 0}

        mock_response = MagicMock()
        mock_response.points = [fake_point]
        mock_client.query_points.return_value = mock_response

        result = qdrant_mod.search([0.1] * 768, top_k=5)
        assert len(result) == 1
        assert result[0].score == 0.95

    def test_filtro_language(self, mock_client):
        qdrant_mod._client = mock_client
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        qdrant_mod.search([0.1] * 768, top_k=5, language="en")

        call_kwargs = mock_client.query_points.call_args[1]
        assert call_kwargs["query_filter"] is not None

    def test_sin_filtros_filter_es_none(self, mock_client):
        qdrant_mod._client = mock_client
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        qdrant_mod.search([0.1] * 768, top_k=5)

        call_kwargs = mock_client.query_points.call_args[1]
        assert call_kwargs["query_filter"] is None


# ---------------------------------------------------------------------------
# get_point
# ---------------------------------------------------------------------------

class TestGetPoint:
    def test_retorna_none_si_no_existe(self, mock_client):
        qdrant_mod._client = mock_client
        mock_client.retrieve.return_value = []

        result = qdrant_mod.get_point("uuid-inexistente")
        assert result is None

    def test_retorna_punto_si_existe(self, mock_client):
        qdrant_mod._client = mock_client
        fake_point = MagicMock()
        mock_client.retrieve.return_value = [fake_point]

        result = qdrant_mod.get_point("uuid-1")
        assert result is fake_point


# ---------------------------------------------------------------------------
# delete_points_for_article
# ---------------------------------------------------------------------------

class TestDeletePointsForArticle:
    def test_llama_delete(self, mock_client):
        qdrant_mod._client = mock_client
        qdrant_mod.delete_points_for_article("sciam_2012_01_test")
        mock_client.delete.assert_called_once()


# ---------------------------------------------------------------------------
# collection_stats
# ---------------------------------------------------------------------------

class TestCollectionStats:
    def test_retorna_dict_con_claves(self, mock_client):
        qdrant_mod._client = mock_client
        mock_info = MagicMock()
        mock_info.points_count         = 8800
        mock_info.indexed_vectors_count = 8800
        mock_info.status               = "green"
        mock_info.optimizer_status     = "ok"
        mock_client.get_collection.return_value = mock_info

        stats = qdrant_mod.collection_stats()
        assert stats["points_count"] == 8800
        assert stats["status"] == "green"
        assert "indexed_vectors_count" in stats
