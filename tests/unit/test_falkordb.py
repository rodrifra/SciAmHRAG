"""
tests/unit/test_falkordb.py

Tests unitarios para src/db/falkordb.py.
Usan mocks — no requieren FalkorDB levantado.

Ejecutar:
    cd <repository root>
    source .venv/bin/activate
    python3 -m pytest tests/unit/test_falkordb.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import src.db.falkordb as falkordb_mod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_singletons():
    falkordb_mod._db    = None
    falkordb_mod._graph = None
    yield
    falkordb_mod._db    = None
    falkordb_mod._graph = None


@pytest.fixture
def mock_graph():
    with patch("src.db.falkordb.FalkorDB") as mock_cls:
        mock_db       = MagicMock()
        mock_g        = MagicMock()
        mock_result   = MagicMock()
        mock_result.result_set = []

        mock_cls.return_value           = mock_db
        mock_db.select_graph.return_value = mock_g
        mock_g.query.return_value       = mock_result

        yield mock_g, mock_result


# ---------------------------------------------------------------------------
# get_graph
# ---------------------------------------------------------------------------

class TestGetGraph:
    def test_crea_grafo_primera_vez(self, mock_graph):
        g = falkordb_mod.get_graph()
        assert g is not None

    def test_singleton(self, mock_graph):
        g1 = falkordb_mod.get_graph()
        g2 = falkordb_mod.get_graph()
        assert g1 is g2

    def test_close_resetea(self, mock_graph):
        falkordb_mod.get_graph()
        falkordb_mod.close_client()
        assert falkordb_mod._graph is None
        assert falkordb_mod._db    is None


# ---------------------------------------------------------------------------
# upsert_article
# ---------------------------------------------------------------------------

class TestUpsertArticle:
    def test_llama_query(self, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.upsert_article("sciam_2012_01_test", "Test", "en", "2012-01-01")
        mock_g.query.assert_called_once()

    def test_query_contiene_merge(self, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.upsert_article("sciam_2012_01_test", "Test", "en", "2012-01-01")
        cypher = mock_g.query.call_args[0][0]
        assert "MERGE" in cypher
        assert "Article" in cypher

    def test_params_correctos(self, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.upsert_article("art-001", "Título", "es", "2013-06-01")
        params = mock_g.query.call_args[0][1]
        assert params["article_id"] == "art-001"
        assert params["language"]   == "es"


# ---------------------------------------------------------------------------
# upsert_concept
# ---------------------------------------------------------------------------

class TestUpsertConcept:
    def test_llama_query_dos_veces(self, mock_graph):
        """upsert_concept hace 2 queries: MERGE concepto + MERGE INSTANCE_OF."""
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.upsert_concept("c-001", "Quantum Computing", "ComputerScience")
        assert mock_g.query.call_count == 2

    def test_primera_query_contiene_merge_concept(self, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.upsert_concept("c-001", "Quantum Computing", "ComputerScience")
        first_cypher = mock_g.query.call_args_list[0][0][0]
        assert "ScientificConcept" in first_cypher
        assert "MERGE" in first_cypher

    def test_segunda_query_contiene_instance_of(self, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.upsert_concept("c-001", "Quantum Computing", "ComputerScience")
        second_cypher = mock_g.query.call_args_list[1][0][0]
        assert "INSTANCE_OF" in second_cypher


# ---------------------------------------------------------------------------
# link_about / link_discusses / link_primary_area
# ---------------------------------------------------------------------------

class TestLinkArticleConcept:
    @pytest.mark.parametrize("fn,rel_type", [
        ("link_about",        "ABOUT"),
        ("link_discusses",    "DISCUSSES"),
        ("link_primary_area", "HAS_PRIMARY_AREA"),
    ])
    def test_relacion_correcta(self, fn, rel_type, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        getattr(falkordb_mod, fn)("art-001", "c-001")
        cypher = mock_g.query.call_args[0][0]
        assert rel_type in cypher


# ---------------------------------------------------------------------------
# get_concepts_for_article
# ---------------------------------------------------------------------------

class TestGetConceptsForArticle:
    def test_retorna_lista_vacia_sin_resultados(self, mock_graph):
        mock_g, mock_result = mock_graph
        falkordb_mod._graph = mock_g
        mock_result.result_set = []

        result = falkordb_mod.get_concepts_for_article("art-001")
        assert result == []

    def test_mapea_campos_correctamente(self, mock_graph):
        mock_g, mock_result = mock_graph
        falkordb_mod._graph = mock_g
        mock_result.result_set = [
            ["ABOUT", "c-001", "Dark Matter", "Physics"],
            ["DISCUSSES", "c-002", "WIMPs", "Physics"],
        ]

        result = falkordb_mod.get_concepts_for_article("art-001")
        assert len(result) == 2
        assert result[0]["rel"]  == "ABOUT"
        assert result[0]["name"] == "Dark Matter"
        assert result[1]["concept_id"] == "c-002"

    def test_query_contiene_about_discusses_primary(self, mock_graph):
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.get_concepts_for_article("art-001")
        cypher = mock_g.query.call_args[0][0]
        assert "ABOUT" in cypher
        assert "DISCUSSES" in cypher
        assert "HAS_PRIMARY_AREA" in cypher


# ---------------------------------------------------------------------------
# get_related_articles
# ---------------------------------------------------------------------------

class TestGetRelatedArticles:
    def test_retorna_lista_vacia(self, mock_graph):
        mock_g, mock_result = mock_graph
        falkordb_mod._graph = mock_g
        mock_result.result_set = []

        result = falkordb_mod.get_related_articles("art-001")
        assert result == []

    def test_mapea_shared_concepts(self, mock_graph):
        mock_g, mock_result = mock_graph
        falkordb_mod._graph = mock_g
        mock_result.result_set = [
            ["art-002", "Related Article", 3],
        ]

        result = falkordb_mod.get_related_articles("art-001")
        assert result[0]["shared_concepts"] == 3
        assert result[0]["article_id"]      == "art-002"

    def test_excluye_articulo_origen(self, mock_graph):
        """El Cypher debe filtrar b.article_id <> article_id."""
        mock_g, _ = mock_graph
        falkordb_mod._graph = mock_g

        falkordb_mod.get_related_articles("art-001")
        cypher = mock_g.query.call_args[0][0]
        assert "<>" in cypher


# ---------------------------------------------------------------------------
# graph_stats
# ---------------------------------------------------------------------------

class TestGraphStats:
    def test_retorna_nodes_y_relations(self, mock_graph):
        mock_g, mock_result = mock_graph
        falkordb_mod._graph = mock_g

        # Primera query (nodos), segunda (relaciones)
        result_nodes = MagicMock()
        result_nodes.result_set = [["Article", 271], ["ScientificConcept", 4663]]
        result_rels  = MagicMock()
        result_rels.result_set  = [["ABOUT", 1760], ["DISCUSSES", 2606]]
        mock_g.query.side_effect = [result_nodes, result_rels]

        stats = falkordb_mod.graph_stats()
        assert stats["nodes"]["Article"]           == 271
        assert stats["relations"]["ABOUT"]         == 1760
        assert stats["nodes"]["ScientificConcept"] == 4663
