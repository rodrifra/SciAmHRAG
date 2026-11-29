"""
tests/unit/test_postgres.py

Tests unitarios para src/db/postgres.py.
Usan mocks — no requieren PostgreSQL levantado.

Ejecutar:
    cd <repository root>
    source .venv/bin/activate
    python3 -m pytest tests/unit/test_postgres.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import src.db.postgres as pg


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_pool():
    """Resetea el singleton de pool entre tests."""
    pg._pool = None
    yield
    pg._pool = None


@pytest.fixture
def mock_pool():
    with patch("src.db.postgres.pool.ThreadedConnectionPool") as mock_cls:
        mock_instance = MagicMock()
        mock_conn     = MagicMock()
        mock_cur      = MagicMock()

        mock_cls.return_value          = mock_instance
        mock_instance.getconn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = lambda s: mock_cur
        mock_conn.cursor.return_value.__exit__  = MagicMock(return_value=False)
        mock_cur.__enter__ = lambda s: mock_cur
        mock_cur.__exit__  = MagicMock(return_value=False)

        yield mock_instance, mock_conn, mock_cur


# ---------------------------------------------------------------------------
# get_pool
# ---------------------------------------------------------------------------

class TestGetPool:
    def test_crea_pool_primera_vez(self):
        with patch("src.db.postgres.pool.ThreadedConnectionPool") as mock_cls:
            mock_cls.return_value = MagicMock()
            pool1 = pg.get_pool()
            assert pool1 is not None
            mock_cls.assert_called_once()

    def test_singleton_misma_instancia(self):
        with patch("src.db.postgres.pool.ThreadedConnectionPool") as mock_cls:
            mock_cls.return_value = MagicMock()
            pool1 = pg.get_pool()
            pool2 = pg.get_pool()
            assert pool1 is pool2
            mock_cls.assert_called_once()

    def test_close_pool_resetea_singleton(self):
        with patch("src.db.postgres.pool.ThreadedConnectionPool") as mock_cls:
            mock_cls.return_value = MagicMock()
            pg.get_pool()
            pg.close_pool()
            assert pg._pool is None


# ---------------------------------------------------------------------------
# get_conn / get_cursor
# ---------------------------------------------------------------------------

class TestGetConn:
    def test_commit_en_exito(self, mock_pool):
        mock_instance, mock_conn, _ = mock_pool
        pg._pool = mock_instance

        with pg.get_conn() as conn:
            pass

        mock_conn.commit.assert_called_once()
        mock_conn.rollback.assert_not_called()

    def test_rollback_en_excepcion(self, mock_pool):
        mock_instance, mock_conn, _ = mock_pool
        pg._pool = mock_instance

        with pytest.raises(ValueError):
            with pg.get_conn():
                raise ValueError("fallo")

        mock_conn.rollback.assert_called_once()
        mock_conn.commit.assert_not_called()

    def test_putconn_siempre(self, mock_pool):
        mock_instance, mock_conn, _ = mock_pool
        pg._pool = mock_instance

        try:
            with pg.get_conn():
                raise RuntimeError("error")
        except RuntimeError:
            pass

        mock_instance.putconn.assert_called_once_with(mock_conn)


# ---------------------------------------------------------------------------
# insert_article
# ---------------------------------------------------------------------------

class TestInsertArticle:
    def test_retorna_id(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.fetchone.return_value = (42,)

        article = {
            "article_id":   "sciam_2012_01_test",
            "title":        "Test Article",
            "journal":      "Scientific American",
            "language":     "en",
            "issue_date":   "2012-01-01",
            "pdf_path":     "/path/to/pdf",
        }
        result = pg.insert_article(article)
        assert result == 42

    def test_defaults_opcionales(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.fetchone.return_value = (1,)

        article = {
            "article_id": "sciam_2012_01_test",
            "title":      "Test",
            "journal":    "SciAm",
            "language":   "en",
            "issue_date": "2012-01-01",
            "pdf_path":   "/path",
        }
        pg.insert_article(article)

        # Verifica que se añaden defaults opcionales
        assert article["processing_status"] == "pending"
        assert article["abstract"] is None
        assert article["volume"] is None

    def test_sql_contiene_on_conflict(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.fetchone.return_value = (1,)

        article = {
            "article_id": "x", "title": "x", "journal": "x",
            "language": "en", "issue_date": "2012-01-01", "pdf_path": "x",
        }
        pg.insert_article(article)

        sql_used = mock_cur.execute.call_args[0][0]
        assert "ON CONFLICT" in sql_used
        assert "DO UPDATE" in sql_used


# ---------------------------------------------------------------------------
# upsert_author
# ---------------------------------------------------------------------------

class TestUpsertAuthor:
    def test_retorna_id(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.fetchone.return_value = (7,)

        result = pg.upsert_author("Ada Lovelace")
        assert result == 7

    def test_idempotente_on_conflict(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.fetchone.return_value = (7,)

        pg.upsert_author("Ada Lovelace")
        sql_used = mock_cur.execute.call_args[0][0]
        assert "ON CONFLICT" in sql_used


# ---------------------------------------------------------------------------
# insert_chunks_bulk
# ---------------------------------------------------------------------------

class TestInsertChunksBulk:
    def test_lista_vacia_retorna_cero(self):
        result = pg.insert_chunks_bulk([])
        assert result == 0

    def test_rowcount_correcto(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.rowcount = 3

        chunks = [
            {"article_id": 1, "chunk_order": i, "content": f"chunk {i}",
             "token_count": 100}
            for i in range(1, 4)
        ]
        with patch("src.db.postgres.execute_values"):
            result = pg.insert_chunks_bulk(chunks)
        assert result == 3

    def test_usa_execute_values(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.rowcount = 1

        with patch("src.db.postgres.execute_values") as mock_ev:
            chunks = [{"article_id": 1, "chunk_order": 1,
                       "content": "x", "token_count": 10}]
            pg.insert_chunks_bulk(chunks)
            mock_ev.assert_called_once()


# ---------------------------------------------------------------------------
# db_stats
# ---------------------------------------------------------------------------

class TestDbStats:
    def test_retorna_dict_con_claves(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance
        mock_cur.fetchone.return_value = {
            "articles": 271, "chunks": 8800,
            "authors": 54, "articles_con_chunks": 271,
        }

        stats = pg.db_stats()
        assert "articles" in stats
        assert "chunks" in stats
        assert stats["articles"] == 271


# ---------------------------------------------------------------------------
# update_article_status
# ---------------------------------------------------------------------------

class TestUpdateArticleStatus:
    def test_llama_execute_con_params(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance

        pg.update_article_status(42, "completed")
        mock_cur.execute.assert_called_once()
        args = mock_cur.execute.call_args[0]
        assert "completed" in args[1]
        assert 42 in args[1]

    def test_acepta_error_opcional(self, mock_pool):
        mock_instance, mock_conn, mock_cur = mock_pool
        pg._pool = mock_instance

        pg.update_article_status(1, "failed", error="timeout")
        args = mock_cur.execute.call_args[0]
        assert "timeout" in args[1]
