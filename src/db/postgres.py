"""
src/db/postgres.py
Connection pool + CRUD para PostgreSQL (sciam_db).
"""

import logging
from contextlib import contextmanager
from typing import Optional

from psycopg2 import pool
from psycopg2.extras import RealDictCursor, execute_values

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import (
    POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB,
    POSTGRES_USER, POSTGRES_PASSWORD
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pool singleton
# ---------------------------------------------------------------------------

_pool: Optional[pool.ThreadedConnectionPool] = None


def get_pool() -> pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = pool.ThreadedConnectionPool(
            minconn=1, maxconn=10,
            host=POSTGRES_HOST, port=POSTGRES_PORT,
            dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD,
        )
        log.info("PostgreSQL pool iniciado (%s:%s/%s)", POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB)
    return _pool


def close_pool() -> None:
    global _pool
    if _pool:
        _pool.closeall()
        _pool = None
        log.info("PostgreSQL pool cerrado")


@contextmanager
def get_conn():
    p = get_pool()
    conn = p.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        p.putconn(conn)


@contextmanager
def get_cursor(dict_cursor: bool = False):
    with get_conn() as conn:
        factory = RealDictCursor if dict_cursor else None
        with conn.cursor(cursor_factory=factory) as cur:
            yield cur


# ---------------------------------------------------------------------------
# Articles
# ---------------------------------------------------------------------------

def insert_article(article: dict) -> int:
    """
    Obligatorias: article_id, title, journal, language, issue_date, pdf_path
    Opcionales:   volume, issue_number, page_start, page_end,
                  abstract, abstract_source, word_count, processing_status
    Retorna: id (PK serial)
    """
    sql = """
        INSERT INTO articles (
            article_id, title, journal, language, issue_date, pdf_path,
            volume, issue_number, page_start, page_end,
            abstract, abstract_source, word_count, processing_status
        ) VALUES (
            %(article_id)s, %(title)s, %(journal)s, %(language)s,
            %(issue_date)s, %(pdf_path)s,
            %(volume)s, %(issue_number)s, %(page_start)s, %(page_end)s,
            %(abstract)s, %(abstract_source)s, %(word_count)s, %(processing_status)s
        )
        ON CONFLICT (article_id) DO UPDATE
            SET processing_status = EXCLUDED.processing_status,
                updated_at = CURRENT_TIMESTAMP
        RETURNING id
    """
    for k in ('volume', 'issue_number', 'page_start', 'page_end',
              'abstract', 'abstract_source', 'word_count'):
        article.setdefault(k, None)
    article.setdefault('processing_status', 'pending')
    with get_cursor() as cur:
        cur.execute(sql, article)
        return cur.fetchone()[0]


def update_article_status(pk_id: int, status: str, error: str = None) -> None:
    """status: pending | processing | completed | failed"""
    sql = "UPDATE articles SET processing_status=%s, processing_error=%s WHERE id=%s"
    with get_cursor() as cur:
        cur.execute(sql, (status, error, pk_id))


def get_article(pk_id: int) -> Optional[dict]:
    with get_cursor(dict_cursor=True) as cur:
        cur.execute("SELECT * FROM articles WHERE id = %s", (pk_id,))
        return cur.fetchone()


def get_article_by_article_id(article_id: str) -> Optional[dict]:
    with get_cursor(dict_cursor=True) as cur:
        cur.execute("SELECT * FROM articles WHERE article_id = %s", (article_id,))
        return cur.fetchone()


def list_articles(year: Optional[int] = None) -> list:
    if year:
        sql = "SELECT * FROM articles WHERE EXTRACT(year FROM issue_date)=%s ORDER BY issue_date, id"
        params = (year,)
    else:
        sql = "SELECT * FROM articles ORDER BY issue_date, id"
        params = ()
    with get_cursor(dict_cursor=True) as cur:
        cur.execute(sql, params)
        return cur.fetchall()

def list_articles_by_stem(year: int, stem: str) -> list:
    """
    Retorna artículos de un año cuyo pdf_path termina en /STEM.pdf.
    Solo artículos con processing_status = 'completed'.
    """
    sql = """
        SELECT * FROM articles
        WHERE EXTRACT(year FROM issue_date) = %s
          AND pdf_path LIKE %s
          AND processing_status = 'completed'
        ORDER BY id
    """
    pattern = f"%/{stem}.pdf"
    with get_cursor(dict_cursor=True) as cur:
        cur.execute(sql, (year, pattern))
        return cur.fetchall()

# ---------------------------------------------------------------------------
# Authors
# ---------------------------------------------------------------------------

def upsert_author(name: str, affiliation: str = None, orcid: str = None) -> int:
    """Retorna author id."""
    sql = """
        INSERT INTO authors (name, affiliation, orcid)
        VALUES (%s, %s, %s)
        ON CONFLICT (name) DO UPDATE
            SET affiliation = COALESCE(EXCLUDED.affiliation, authors.affiliation),
                orcid       = COALESCE(EXCLUDED.orcid, authors.orcid)
        RETURNING id
    """
    with get_cursor() as cur:
        cur.execute(sql, (name, affiliation, orcid))
        return cur.fetchone()[0]


def link_article_author(article_id: int, author_id: int, author_order: int) -> None:
    sql = """
        INSERT INTO article_authors (article_id, author_id, author_order)
        VALUES (%s, %s, %s)
        ON CONFLICT DO NOTHING
    """
    with get_cursor() as cur:
        cur.execute(sql, (article_id, author_id, author_order))


def get_authors_for_article(article_id: int) -> list:
    sql = """
        SELECT a.*, aa.author_order FROM authors a
        JOIN article_authors aa ON aa.author_id = a.id
        WHERE aa.article_id = %s
        ORDER BY aa.author_order
    """
    with get_cursor(dict_cursor=True) as cur:
        cur.execute(sql, (article_id,))
        return cur.fetchall()


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def insert_section(section: dict) -> int:
    """
    Obligatorias: article_id, section_order, content
    Opcionales:   title, token_count
    Retorna: section id
    """
    sql = """
        INSERT INTO sections (article_id, section_order, title, content, token_count)
        VALUES (%(article_id)s, %(section_order)s, %(title)s, %(content)s, %(token_count)s)
        RETURNING id
    """
    section.setdefault('title', None)
    section.setdefault('token_count', None)
    with get_cursor() as cur:
        cur.execute(sql, section)
        return cur.fetchone()[0]


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

def insert_chunks_bulk(chunks: list[dict]) -> int:
    """
    chunk keys: article_id, section_id (opcional), chunk_order (1-based),
                content, token_count, embedding_id (opcional)
    Retorna: rowcount
    """
    if not chunks:
        return 0
    rows = [(
        c['article_id'], c.get('section_id'), c['chunk_order'],
        c['content'], c['token_count'], c.get('embedding_id'),
    ) for c in chunks]
    sql = """
        INSERT INTO chunks (article_id, section_id, chunk_order, content, token_count, embedding_id)
        VALUES %s
        ON CONFLICT DO NOTHING
    """
    with get_cursor() as cur:
        execute_values(cur, sql, rows)
        return cur.rowcount


def update_chunk_embedding_id(chunk_pk: int, embedding_id: str) -> None:
    """Vincula chunk con su vector en Qdrant."""
    sql = "UPDATE chunks SET embedding_id=%s WHERE id=%s"
    with get_cursor() as cur:
        cur.execute(sql, (embedding_id, chunk_pk))


def get_chunks_for_article(article_id: int) -> list:
    sql = "SELECT * FROM chunks WHERE article_id=%s ORDER BY chunk_order"
    with get_cursor(dict_cursor=True) as cur:
        cur.execute(sql, (article_id,))
        return cur.fetchall()


def get_chunk_by_embedding_id(embedding_id: str) -> Optional[dict]:
    """Lookup inverso: desde Qdrant uuid → chunk PG."""
    sql = "SELECT * FROM chunks WHERE embedding_id=%s"
    with get_cursor(dict_cursor=True) as cur:
        cur.execute(sql, (embedding_id,))
        return cur.fetchone()


# ---------------------------------------------------------------------------
# Stats / health
# ---------------------------------------------------------------------------

def db_stats() -> dict:
    sql = """
        SELECT
            (SELECT COUNT(*) FROM articles) AS articles,
            (SELECT COUNT(*) FROM chunks)   AS chunks,
            (SELECT COUNT(*) FROM authors)  AS authors,
            (SELECT COUNT(DISTINCT article_id) FROM chunks) AS articles_con_chunks
    """
    with get_cursor(dict_cursor=True) as cur:
        cur.execute(sql)
        return dict(cur.fetchone())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import json
    print(json.dumps(db_stats(), indent=2))
    close_pool()
