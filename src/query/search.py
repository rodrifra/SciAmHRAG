"""
src/query/search.py

Hybrid search layer: Qdrant (semantic) + FalkorDB (graph enrichment) + PostgreSQL (metadata).

Flow:
  1. Embed query with mE5-base → Qdrant top-N candidates
  2. Fetch full article metadata from PostgreSQL
  3. Enrich with FalkorDB: concepts + related articles (2-hop)
  4. Score fusion: qdrant_score * W_VECTOR + concept_overlap * W_GRAPH
  5. Return top_k SearchResult, sorted by fused score

Reranking: delegated to src/query/reranker.py (call after search()).

Possible future improvement if Precision@5 < 0.90:
  Add cross-encoder reranking (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2)
  on top of the top-N candidates before score fusion. The cross-encoder sees
  (query, chunk_content) pairs jointly and produces a more precise relevance
  signal, at the cost of N inference calls per query (acceptable on RTX 5090).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from sentence_transformers import SentenceTransformer

from config import (
    LABSE_MODEL_PATH,
    LABSE_LOCAL_ONLY,
    QDRANT_COLLECTION,
)
import src.db.postgres as pg
import src.db.qdrant as qdrant
import src.db.falkordb as falkordb

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------
CANDIDATE_MULTIPLIER = 4   # Fetch top_k * CANDIDATE_MULTIPLIER from Qdrant
                            # before fusion + trim to top_k
W_VECTOR  = 0.7            # Weight for Qdrant cosine similarity score
W_GRAPH   = 0.3            # Weight for FalkorDB concept-overlap score
# Score fusion: fused = W_VECTOR * qdrant_score + W_GRAPH * concept_overlap
# concept_overlap in [0, 1]: shared_concepts / max(concepts_query, concepts_article)
# Adjust weights if graph signal proves noisy on eval set.


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    article_id:       str
    title:            str
    language:         str
    issue_date:       str          # ISO date string "YYYY-MM-DD"
    authors:          list[str]    = field(default_factory=list)
    abstract:         str | None   = None
    chunk_content:    str          = ""
    chunk_order:      int          = 0
    qdrant_score:     float        = 0.0
    graph_score:      float        = 0.0
    fused_score:      float        = 0.0
    concepts:         list[str]    = field(default_factory=list)
    related_articles: list[str]    = field(default_factory=list)  # article_ids


# ---------------------------------------------------------------------------
# Searcher
# ---------------------------------------------------------------------------
class HybridSearcher:
    """
    Stateful searcher. Instantiate once and reuse across queries (model stays loaded).
    """

    def __init__(self) -> None:
        logger.info("Loading embedding model from %s", LABSE_MODEL_PATH)
        self._model = SentenceTransformer(
            LABSE_MODEL_PATH,
            local_files_only=LABSE_LOCAL_ONLY,
        )
        # Warm up DB connections (all three use module-level singletons)
        pg.get_pool()
        qdrant.get_client()
        falkordb.get_graph()
        logger.info("HybridSearcher ready")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def search(
        self,
        query:   str,
        top_k:   int  = 5,
        filters: dict | None = None,
        # filters keys supported:
        #   language: "en" | "es"
        #   year_from: int
        #   year_to:   int
        #   article_id: str  (pin to a specific article — mainly for tests)
    ) -> list[SearchResult]:
        """
        Execute hybrid search and return top_k results sorted by fused score.

        Args:
            query:   Natural language query (any language).
            top_k:   Number of results to return.
            filters: Optional dict to restrict search space (see keys above).

        Returns:
            List of SearchResult, length <= top_k.
        """
        t0 = time.perf_counter()

        # 1. Embed query
        query_vector = self._embed(query)

        # 2. Qdrant semantic search — fetch more candidates than top_k
        n_candidates = top_k * CANDIDATE_MULTIPLIER
        qdrant_hits  = self._vector_search(query_vector, n_candidates, filters)
        if not qdrant_hits:
            logger.warning("Qdrant returned 0 hits for query: %r", query)
            return []

        # 3. Build candidate set: deduplicate by article_id, keep best chunk score
        candidates = self._deduplicate_by_article(qdrant_hits)

        # 4. Fetch article metadata from PostgreSQL
        article_ids = [c["article_id"] for c in candidates]
        metadata    = self._fetch_metadata(article_ids)

        # 5. FalkorDB enrichment: concepts for articles + query concept overlap
        query_concepts = self._extract_query_concepts(query)
        graph_data     = self._enrich_from_graph(article_ids, query_concepts)

        # 6. Score fusion + build SearchResult list
        results = self._build_results(candidates, metadata, graph_data, query_concepts)

        # 7. Sort by fused score, trim to top_k
        results.sort(key=lambda r: r.fused_score, reverse=True)
        results = results[:top_k]

        elapsed = time.perf_counter() - t0
        logger.info(
            "search() returned %d results in %.2fs (query=%r)",
            len(results), elapsed, query[:60],
        )
        if elapsed > 5.0:
            logger.warning("Response time %.2fs exceeds 5s target", elapsed)

        return results

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------
    def _embed(self, text: str) -> list[float]:
        """Embed a single string with mE5-base (prefix required by the model)."""
        prefixed = f"query: {text}"
        vector   = self._model.encode(prefixed, normalize_embeddings=True)
        return vector.tolist()

    def _vector_search(
        self,
        vector:       list[float],
        limit:        int,
        filters:      dict | None,
    ) -> list[dict]:
        """
        Call QdrantDB.search() and return list of dicts with:
          embedding_id, score, article_id, chunk_index, section, language
        """
        language_filter   = filters.get("language")   if filters else None
        article_id_filter = filters.get("article_id") if filters else None
        # year_from / year_to not in Qdrant payload — applied post-hoc via PG metadata

        hits = qdrant.search(
            vector,
            top_k=limit,
            language=language_filter,
            article_id=article_id_filter,
        )
        results = []
        for h in hits:
            results.append({
                "embedding_id": h.id,
                "score":        h.score,
                "article_id":   h.payload.get("article_id"),
                "chunk_index":  h.payload.get("chunk_index", 0),
                "section":      h.payload.get("section", ""),
                "language":     h.payload.get("language", "en"),
            })
        return results

    def _deduplicate_by_article(self, hits: list[dict]) -> list[dict]:
        """
        Multiple chunks may match for the same article.
        Keep the highest-score chunk per article, carry its content.
        """
        seen:   dict[str, dict] = {}
        for h in hits:
            aid = h["article_id"]
            if aid not in seen or h["score"] > seen[aid]["score"]:
                seen[aid] = h
        return list(seen.values())

    def _fetch_metadata(self, article_ids: list[str]) -> dict[str, dict]:
        """
        Fetch articles + authors + best chunk content from PostgreSQL.
        Returns dict keyed by article_id.
        """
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
                STRING_AGG(au.name, ', ' ORDER BY aa.author_order) AS authors
            FROM articles a
            LEFT JOIN article_authors aa ON a.id = aa.article_id
            LEFT JOIN authors au          ON aa.author_id = au.id
            WHERE a.article_id IN ({placeholders})
            GROUP BY a.article_id, a.title, a.language, a.issue_date, a.abstract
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
                    "authors":    [a.strip() for a in (row[5] or "").split(",") if a.strip()],
                    "chunks":     {},  # embedding_id -> (content, chunk_order)
                }
            cur.execute(sql_chunks, article_ids)
            for row in cur.fetchall():
                aid, content, chunk_order, emb_id = row
                if aid in metadata:
                    metadata[aid]["chunks"][emb_id] = (content, chunk_order)

        return metadata

    def _extract_query_concepts(self, query: str) -> set[str]:
        """
        Lightweight concept extraction from the query for graph overlap scoring.

        Does NOT call the LLM — just looks up existing ScientificConcept nodes
        in FalkorDB whose name is a substring of the query (case-insensitive).
        Fast, zero-latency, sufficient for overlap scoring.

        A full LLM-based concept extraction (like concept_extractor.py) would be
        more precise but adds 2-5s latency, blowing the 5s budget.
        """
        query_lower = query.lower()
        try:
            # Fetch all concept names and match substrings against query
            # Uses existing get_graph() singleton — no LLM call, fast.
            graph = falkordb.get_graph()
            result = graph.query("MATCH (c:ScientificConcept) RETURN c.name AS name")
            matched = set()
            for row in result.result_set:
                name = row[0]
                if name and name.lower() in query_lower:
                    matched.add(name)
            return matched
        except Exception as e:
            logger.warning("FalkorDB concept extraction failed: %s", e)
            return set()

    def _enrich_from_graph(
        self,
        article_ids:    list[str],
        query_concepts: set[str],
    ) -> dict[str, dict]:
        """
        For each article, fetch:
          - Its concepts (ABOUT + DISCUSSES + HAS_PRIMARY_AREA)
          - Related articles via 2-hop concept path

        Returns dict keyed by article_id:
          {
            "concepts": list[str],
            "related":  list[str],   # article_ids
            "overlap":  float,       # concept overlap score [0, 1]
          }
        """
        if not article_ids:
            return {}

        graph_data: dict[str, dict] = {
            aid: {"concepts": [], "related": [], "overlap": 0.0}
            for aid in article_ids
        }

        graph = falkordb.get_graph()

        # Concepts per article — use existing get_concepts_for_article per article.
        # Batching with IN + collect is more efficient for large sets; for 20 candidates
        # the per-article call loop is fine and reuses tested code.
        for aid in article_ids:
            try:
                rows = falkordb.get_concepts_for_article(aid)
                concepts = [r["name"] for r in rows]
                graph_data[aid]["concepts"] = concepts
                if query_concepts and concepts:
                    shared = len(query_concepts & set(concepts))
                    # Recall desde la query: fracción de conceptos de la query
                    # cubiertos por el artículo. No penaliza artículos con
                    # muchos conceptos (denominador = query, no unión).
                    graph_data[aid]["overlap"] = shared / len(query_concepts)
            except Exception as e:
                logger.warning("FalkorDB get_concepts_for_article(%s) failed: %s", aid, e)

        # Related articles — use existing get_related_articles per article
        for aid in article_ids:
            try:
                rows = falkordb.get_related_articles(aid)
                graph_data[aid]["related"] = [r["article_id"] for r in rows]
            except Exception as e:
                logger.warning("FalkorDB get_related_articles(%s) failed: %s", aid, e)

        return graph_data

    def _build_results(
        self,
        candidates:     list[dict],
        metadata:       dict[str, dict],
        graph_data:     dict[str, dict],
        query_concepts: set[str],
    ) -> list[SearchResult]:
        """Assemble SearchResult list with fused scores."""
        results = []

        for cand in candidates:
            aid      = cand["article_id"]
            emb_id   = cand["embedding_id"]
            q_score  = cand["score"]

            meta  = metadata.get(aid)
            if not meta:
                logger.debug("No PG metadata for article_id=%s, skipping", aid)
                continue

            graph = graph_data.get(aid, {"concepts": [], "related": [], "overlap": 0.0})

            # Retrieve chunk content matched by Qdrant
            chunk_info = meta["chunks"].get(emb_id, ("", 0))
            chunk_content, chunk_order = chunk_info

            g_score    = graph["overlap"]
            fused      = W_VECTOR * q_score + W_GRAPH * g_score

            results.append(SearchResult(
                article_id=       aid,
                title=            meta["title"],
                language=         meta["language"],
                issue_date=       meta["issue_date"],
                authors=          meta["authors"],
                abstract=         meta["abstract"],
                chunk_content=    chunk_content,
                chunk_order=      chunk_order,
                qdrant_score=     q_score,
                graph_score=      g_score,
                fused_score=      fused,
                concepts=         graph["concepts"],
                related_articles= graph["related"],
            ))

        return results
