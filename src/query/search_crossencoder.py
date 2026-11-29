"""
src/query/search_crossencoder.py

Variante de HybridSearcher con cross-encoder reranking.

Flow:
  1. Embed query con mE5-base → Qdrant top-N candidatos (bi-encoder, rápido)
  2. Cross-encoder reranking: puntúa pares (query, chunk_content) conjuntamente
  3. Enriquecer con FalkorDB: conceptos + artículos relacionados
  4. Score fusion: cross_score * W_CROSS + concept_overlap * W_GRAPH
  5. Retorna top_k SearchResult ordenados por fused_score

Modelo cross-encoder: ms-marco-MiniLM-L-6-v2 (~70MB)
  - Entrenado en MS MARCO passage ranking
  - Produce logit de relevancia para par (query, passage)
  - Más preciso que coseno bi-encoder para reranking
  - Latencia: ~50-150ms para 20 pares en RTX 5090

Comparar contra search.py (bi-encoder puro) ejecutando ambos sobre
tests/queries_test.py y midiendo Precision@5.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import (
    LABSE_MODEL_PATH,
    LABSE_LOCAL_ONLY,
    MODELS_DIR,
)
import src.db.postgres as pg
import src.db.qdrant as qdrant
import src.db.falkordb as falkordb

logger = logging.getLogger(__name__)

CROSS_ENCODER_PATH = str(MODELS_DIR / "ms-marco-MiniLM-L-6-v2")

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------
CANDIDATE_MULTIPLIER   = 4    # Qdrant fetch = top_k * CANDIDATE_MULTIPLIER
W_CROSS                = 0.8  # Weight for cross-encoder score (normalizado)
W_GRAPH                = 0.2  # Weight for FalkorDB concept-overlap score
W_QDRANT               = 0.0  # Weight for bi-encoder score (activo solo en colapso)
COLLAPSE_THRESHOLD     = 0.1  # Rango cross_scores por debajo del cual se considera colapso
# Pesos en modo colapso (cross-encoder no discrimina):
W_CROSS_COLLAPSE   = 0.3
W_GRAPH_COLLAPSE   = 0.3
W_QDRANT_COLLAPSE  = 0.4


# ---------------------------------------------------------------------------
# Result dataclass (idéntico a search.py para poder comparar directamente)
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    article_id:       str
    title:            str
    language:         str
    issue_date:       str
    authors:          list[str]  = field(default_factory=list)
    abstract:         str | None = None
    chunk_content:    str        = ""
    chunk_order:      int        = 0
    qdrant_score:     float      = 0.0   # bi-encoder score original
    cross_score:      float      = 0.0   # cross-encoder score (normalizado)
    graph_score:      float      = 0.0
    fused_score:      float      = 0.0
    concepts:         list[str]  = field(default_factory=list)
    related_articles: list[str]  = field(default_factory=list)
    pdf_path:         str        = ""


# ---------------------------------------------------------------------------
# Searcher
# ---------------------------------------------------------------------------
class HybridSearcherCE:
    """
    HybridSearcher con cross-encoder. Instanciar una vez, reusar.
    Carga dos modelos: mE5-base (bi-encoder) + ms-marco-MiniLM-L-6-v2 (cross-encoder).
    """

    def __init__(self) -> None:
        logger.info("Loading bi-encoder from %s", LABSE_MODEL_PATH)
        import transformers
        transformers.logging.set_verbosity_error()
        self._biencoder = SentenceTransformer(
            LABSE_MODEL_PATH,
            local_files_only=LABSE_LOCAL_ONLY,
        )

        logger.info("Loading cross-encoder from %s", CROSS_ENCODER_PATH)
        self._crossencoder = CrossEncoder(
            CROSS_ENCODER_PATH,
            max_length=512,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        pg.get_pool()
        qdrant.get_client()
        falkordb.get_graph()
        logger.info("HybridSearcherCE ready")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def search(
        self,
        query:              str,
        top_k:              int         = 5,
        filters:            dict | None = None,
        w_cross:            float | None = None,
        w_graph:            float | None = None,
        w_qdrant:           float | None = None,
        collapse_threshold: float | None = None,
    ) -> list[SearchResult]:
        t0 = time.perf_counter()

        # 1. Bi-encoder embed + Qdrant retrieval
        query_vector = self._embed(query)
        n_candidates = top_k * CANDIDATE_MULTIPLIER
        qdrant_hits  = self._vector_search(query_vector, n_candidates, filters)
        if not qdrant_hits:
            logger.warning("Qdrant returned 0 hits for query: %r", query)
            return []

        # 2. Deduplicar por artículo (mejor chunk por artículo)
        candidates = self._deduplicate_by_article(qdrant_hits)

        # 3. Fetch metadata PG (necesitamos chunk_content antes del cross-encoder)
        article_ids = [c["article_id"] for c in candidates]
        metadata    = self._fetch_metadata(article_ids)

        # 4. Cross-encoder reranking sobre pares (query, chunk_content)
        candidates  = self._crossencode(query, candidates, metadata)

        # 5. FalkorDB enrichment
        query_concepts = self._extract_query_concepts(query)
        graph_data     = self._enrich_from_graph(article_ids, query_concepts)

        # 6. Score fusion + build results
        results = self._build_results(
            candidates, metadata, graph_data,
            w_cross=w_cross,
            w_graph=w_graph,
            w_qdrant=w_qdrant,
            collapse_threshold=collapse_threshold,
        )

        results.sort(key=lambda r: r.fused_score, reverse=True)
        results = results[:top_k]

        elapsed = time.perf_counter() - t0
        logger.info(
            "search() [CE] returned %d results in %.2fs (query=%r)",
            len(results), elapsed, query[:60],
        )
        if elapsed > 5.0:
            logger.warning("Response time %.2fs exceeds 5s target", elapsed)

        return results

    def fetch_all_chunks(self, article_id: str) -> dict:
        """
        Devuelve metadata completa de un artículo con todos sus chunks ordenados.
        Retorna dict con: title, authors, issue_date, abstract,
        y chunks: list[tuple[chunk_order, content]] ordenada por chunk_order.
        Retorna {} si el article_id no existe en PostgreSQL.
        """
        metadata = self._fetch_metadata([article_id])
        meta = metadata.get(article_id)
        if not meta:
            logger.warning("fetch_all_chunks: article_id %s not found", article_id)
            return {}

        chunks_sorted = sorted(meta["chunks"].values(), key=lambda x: x[1])
        return {
            "title":      meta["title"],
            "authors":    meta["authors"],
            "issue_date": meta["issue_date"],
            "abstract":   meta["abstract"],
            "pdf_path":   meta["pdf_path"],
            "chunks":     [(order, content) for content, order in chunks_sorted],
        }


    def _embed(self, text: str) -> list[float]:
        vector = self._biencoder.encode(
            f"query: {text}", normalize_embeddings=True
        )
        return vector.tolist()

    def _vector_search(
        self,
        vector:  list[float],
        limit:   int,
        filters: dict | None,
    ) -> list[dict]:
        language_filter   = filters.get("language")   if filters else None
        article_id_filter = filters.get("article_id") if filters else None

        hits = qdrant.search(
            vector,
            top_k=limit,
            language=language_filter,
            article_id=article_id_filter,
        )
        return [
            {
                "embedding_id": h.id,
                "score":        h.score,
                "article_id":   h.payload.get("article_id"),
                "chunk_index":  h.payload.get("chunk_index", 0),
                "section":      h.payload.get("section", ""),
                "language":     h.payload.get("language", "en"),
            }
            for h in hits
        ]

    def _deduplicate_by_article(self, hits: list[dict]) -> list[dict]:
        seen: dict[str, dict] = {}
        for h in hits:
            aid = h["article_id"]
            if aid not in seen or h["score"] > seen[aid]["score"]:
                seen[aid] = h
        return list(seen.values())

    def _crossencode(
        self,
        query:     str,
        candidates: list[dict],
        metadata:  dict[str, dict],
    ) -> list[dict]:
        """
        Puntúa cada candidato con el cross-encoder.
        Añade 'cross_score' (normalizado [0,1] via sigmoid) a cada candidato.
        """
        pairs = []
        for cand in candidates:
            aid      = cand["article_id"]
            emb_id   = cand["embedding_id"]
            meta     = metadata.get(aid, {})
            chunk_content = meta.get("chunks", {}).get(emb_id, ("", 0))[0]
            # Fallback: usar título si no hay chunk content
            text = chunk_content or meta.get("title", "")
            pairs.append((query, text))

        if not pairs:
            return candidates

        # CrossEncoder.predict() devuelve logits — aplicar sigmoid para [0,1]
        logits = self._crossencoder.predict(pairs, show_progress_bar=False)
        scores = torch.sigmoid(torch.tensor(logits)).tolist()
        if isinstance(scores, float):
            scores = [scores]

        for cand, score in zip(candidates, scores):
            cand["cross_score"] = float(score)

        logger.debug(
            "Cross-encoder scored %d candidates (min=%.3f max=%.3f)",
            len(candidates),
            min(scores),
            max(scores),
        )
        return candidates

    def _fetch_metadata(self, article_ids: list[str]) -> dict[str, dict]:
        if not article_ids:
            return {}

        placeholders = ", ".join(["%s"] * len(article_ids))
        sql_article = f"""
            SELECT
                a.article_id,
                a.title,
                a.language,
                a.issue_date::text AS issue_date,
                a.abstract,
                a.pdf_path,
                STRING_AGG(au.name, ', ' ORDER BY aa.author_order) AS authors
            FROM articles a
            LEFT JOIN article_authors aa ON a.id = aa.article_id
            LEFT JOIN authors au          ON aa.author_id = au.id
            WHERE a.article_id IN ({placeholders})
            GROUP BY a.article_id, a.title, a.language, a.issue_date, a.abstract, a.pdf_path
        """
        sql_chunks = f"""
            SELECT
                a.article_id,
                c.content,
                c.chunk_order,
                c.embedding_id
            FROM chunks c
            JOIN articles a ON c.article_id = a.id
            WHERE a.article_id IN ({placeholders})
              AND c.embedding_id IS NOT NULL
            ORDER BY a.article_id, c.chunk_order
        """
        metadata: dict[str, dict] = {}
        with pg.get_cursor() as cur:
            cur.execute(sql_article, article_ids)
            for row in cur.fetchall():
                aid = row[0]
                metadata[aid] = {
                    "article_id": aid,
                    "title":      row[1],
                    "language":   row[2],
                    "issue_date": row[3] or "",
                    "abstract":   row[4],
                    "pdf_path":   row[5] or "",
                    "authors":    [a.strip() for a in (row[6] or "").split(",") if a.strip()],
                    "chunks":     {},
                }
            cur.execute(sql_chunks, article_ids)
            for row in cur.fetchall():
                aid, content, chunk_order, emb_id = row
                if aid in metadata:
                    metadata[aid]["chunks"][emb_id] = (content, chunk_order)
        return metadata

    def _extract_query_concepts(self, query: str) -> set[str]:
        query_lower = query.lower()
        try:
            graph  = falkordb.get_graph()
            result = graph.query("MATCH (c:ScientificConcept) RETURN c.name AS name")
            return {
                row[0] for row in result.result_set
                if row[0] and row[0].lower() in query_lower
            }
        except Exception as e:
            logger.warning("FalkorDB concept extraction failed: %s", e)
            return set()

    def _enrich_from_graph(
        self,
        article_ids:    list[str],
        query_concepts: set[str],
    ) -> dict[str, dict]:
        graph_data: dict[str, dict] = {
            aid: {"concepts": [], "related": [], "overlap": 0.0}
            for aid in article_ids
        }
        for aid in article_ids:
            try:
                rows     = falkordb.get_concepts_for_article(aid)
                concepts = [r["name"] for r in rows]
                graph_data[aid]["concepts"] = concepts
                if query_concepts and concepts:
                    shared = len(query_concepts & set(concepts))
                    graph_data[aid]["overlap"] = shared / len(query_concepts)
            except Exception as e:
                logger.warning("FalkorDB concepts failed for %s: %s", aid, e)
            try:
                rows = falkordb.get_related_articles(aid)
                graph_data[aid]["related"] = [r["article_id"] for r in rows]
            except Exception as e:
                logger.warning("FalkorDB related failed for %s: %s", aid, e)
        return graph_data

    def _build_results(
        self,
        candidates: list[dict],
        metadata:   dict[str, dict],
        graph_data: dict[str, dict],
        w_cross:            float | None = None,
        w_graph:            float | None = None,
        w_qdrant:           float | None = None,
        collapse_threshold: float | None = None,
    ) -> list[SearchResult]:
        # Resolver pesos: parámetro > constante de módulo
        _w_cross  = w_cross  if w_cross  is not None else W_CROSS
        _w_graph  = w_graph  if w_graph  is not None else W_GRAPH
        _w_qdrant = w_qdrant if w_qdrant is not None else W_QDRANT
        _collapse = collapse_threshold if collapse_threshold is not None else COLLAPSE_THRESHOLD

        # Detección de colapso del cross-encoder
        cross_scores = [c.get("cross_score", 0.0) for c in candidates]
        cross_range  = max(cross_scores) - min(cross_scores) if len(cross_scores) > 1 else 1.0
        if cross_range < _collapse:
            logger.warning(
                "Cross-encoder collapse detected (range=%.3f < threshold=%.3f) — activating fallback weights",
                cross_range, _collapse,
            )
            _w_cross  = W_CROSS_COLLAPSE
            _w_graph  = W_GRAPH_COLLAPSE
            _w_qdrant = W_QDRANT_COLLAPSE
        results = []
        for cand in candidates:
            aid    = cand["article_id"]
            emb_id = cand["embedding_id"]
            meta   = metadata.get(aid)
            if not meta:
                logger.debug("No PG metadata for %s, skipping", aid)
                continue

            graph        = graph_data.get(aid, {"concepts": [], "related": [], "overlap": 0.0})
            chunk_info   = meta["chunks"].get(emb_id, ("", 0))
            cross_score  = cand.get("cross_score", 0.0)
            g_score      = graph["overlap"]
            fused        = _w_cross * cross_score + _w_graph * g_score + _w_qdrant * cand["score"]

            results.append(SearchResult(
                article_id=       aid,
                title=            meta["title"],
                language=         meta["language"],
                issue_date=       meta["issue_date"],
                authors=          meta["authors"],
                abstract=         meta["abstract"],
                chunk_content=    chunk_info[0],
                chunk_order=      chunk_info[1],
                qdrant_score=     cand["score"],
                cross_score=      cross_score,
                graph_score=      g_score,
                fused_score=      fused,
                concepts=         graph["concepts"],
                related_articles= graph["related"],
                pdf_path=         meta.get("pdf_path", ""),
            ))
        return results
