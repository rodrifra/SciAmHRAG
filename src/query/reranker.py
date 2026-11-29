"""
src/query/reranker.py

Reranker for HybridSearcher results.

Current strategy: weighted score fusion already done in search.py.
This module applies additional post-hoc adjustments:

  1. Recency boost   — articles closer to query's implicit time window score higher
  2. Concept density — articles covering more query-relevant concepts score higher
  3. Title match     — exact keyword overlap between query tokens and article title

Final score: fused_score * (1 + recency_boost + concept_density + title_match)

These are multiplicative bonuses, not replacements, so the vector signal
from Qdrant remains dominant. Adjust BOOST_* constants after eval.

Possible future improvement if Precision@5 < 0.90:
  Replace or augment with a cross-encoder (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2).
  Load it once in __init__, run rerank(query, results) → scores for top-N candidates.
  On RTX 5090 this adds ~200-400ms for N=20, still within the 5s budget.
  See: https://www.sbert.net/docs/cross_encoder/usage/usage.html
"""

from __future__ import annotations

import logging
import re
from datetime import date

from src.query.search import SearchResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Boost constants — tune after running tests/queries_test.py evaluation
# ---------------------------------------------------------------------------
BOOST_RECENCY_MAX    = 0.10   # +10% max for articles in the same year as query hint
BOOST_CONCEPT_MAX    = 0.10   # +10% max when article concepts fully cover query terms
BOOST_TITLE_MAX      = 0.15   # +15% max for high token overlap between query and title

CORPUS_YEAR_MIN = 2010
CORPUS_YEAR_MAX = 2013


class Reranker:
    """
    Stateless reranker — no model loading, pure score arithmetic.
    Call rerank(query, results) after HybridSearcher.search().
    """

    def rerank(
        self,
        query:   str,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Apply post-hoc boosts and return results sorted by final_score descending.
        Mutates fused_score in place (adds boosts).
        """
        if not results:
            return results

        query_tokens = self._tokenize(query)
        query_year   = self._extract_year_hint(query)

        for r in results:
            boost  = 0.0
            boost += self._recency_boost(r, query_year)
            boost += self._concept_density_boost(r, query_tokens)
            boost += self._title_match_boost(r, query_tokens)

            r.fused_score = r.fused_score * (1.0 + boost)
            logger.debug(
                "rerank: %s | base=%.4f boost=%.4f final=%.4f",
                r.article_id, r.fused_score / (1 + boost), boost, r.fused_score,
            )

        results.sort(key=lambda r: r.fused_score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Individual boost components
    # ------------------------------------------------------------------
    def _recency_boost(self, result: SearchResult, query_year: int | None) -> float:
        """
        If the query contains a year hint (e.g. "from 2010 to 2013"),
        boost articles in that window. Without a hint, neutral (0.0).
        """
        if query_year is None or not result.issue_date:
            return 0.0
        try:
            article_year = int(result.issue_date[:4])
        except (ValueError, IndexError):
            return 0.0

        distance = abs(article_year - query_year)
        if distance == 0:
            return BOOST_RECENCY_MAX
        elif distance == 1:
            return BOOST_RECENCY_MAX * 0.5
        return 0.0

    def _concept_density_boost(
        self, result: SearchResult, query_tokens: set[str]
    ) -> float:
        """
        Fraction of query tokens covered by article concepts.
        E.g. query_tokens={'quantum','computing'}, concepts contain 'quantum computing'
        → both tokens matched → boost = BOOST_CONCEPT_MAX.
        """
        if not query_tokens or not result.concepts:
            return 0.0

        concept_text = " ".join(result.concepts).lower()
        matched = sum(1 for t in query_tokens if t in concept_text)
        coverage = matched / len(query_tokens)
        return BOOST_CONCEPT_MAX * coverage

    def _title_match_boost(
        self, result: SearchResult, query_tokens: set[str]
    ) -> float:
        """
        Fraction of query tokens present in the article title.
        """
        if not query_tokens or not result.title:
            return 0.0

        title_tokens = self._tokenize(result.title)
        matched  = len(query_tokens & title_tokens)
        coverage = matched / len(query_tokens)
        return BOOST_TITLE_MAX * coverage

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Lowercase, strip punctuation, remove stopwords."""
        _STOPWORDS = {
            "a", "an", "the", "and", "or", "of", "in", "on", "to",
            "for", "with", "that", "this", "from", "is", "are", "was",
            "were", "about", "by", "at", "as", "its", "it", "be",
        }
        tokens = re.findall(r"[a-z]+", text.lower())
        return {t for t in tokens if t not in _STOPWORDS and len(t) > 2}

    @staticmethod
    def _extract_year_hint(query: str) -> int | None:
        """
        Find an explicit 4-digit year in the query (e.g. '2011', '2010 to 2013').
        Returns the first year found if it falls within corpus range.
        For ranges like '2010 to 2013', returns the midpoint year.
        """
        years = [int(y) for y in re.findall(r"\b(20[01][0-9])\b", query)]
        years = [y for y in years if CORPUS_YEAR_MIN <= y <= CORPUS_YEAR_MAX]
        if not years:
            return None
        if len(years) >= 2:
            return round(sum(years) / len(years))  # midpoint of range
        return years[0]
