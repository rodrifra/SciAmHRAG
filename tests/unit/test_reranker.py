"""
tests/unit/test_reranker.py

Tests unitarios para src/query/reranker.py.
Sin mocks — Reranker es stateless y no toca BDs.

Ejecutar:
    cd <repository root>
    source .venv/bin/activate
    python3 -m pytest tests/unit/test_reranker.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.query.reranker import Reranker
from src.query.search import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_result(
    article_id:   str   = "art-001",
    title:        str   = "Test Article",
    fused_score:  float = 0.5,
    issue_date:   str   = "2012-06-01",
    concepts:     list  = None,
) -> SearchResult:
    return SearchResult(
        article_id=    article_id,
        title=         title,
        language=      "en",
        issue_date=    issue_date,
        fused_score=   fused_score,
        concepts=      concepts or [],
    )


# ---------------------------------------------------------------------------
# rerank — comportamiento general
# ---------------------------------------------------------------------------

class TestRerank:
    def test_lista_vacia_retorna_vacia(self):
        r = Reranker()
        assert r.rerank("query", []) == []

    def test_ordena_por_fused_score_descendente(self):
        r = Reranker()
        results = [
            make_result("art-1", fused_score=0.3),
            make_result("art-2", fused_score=0.8),
            make_result("art-3", fused_score=0.5),
        ]
        ranked = r.rerank("neutral query", results)
        scores = [x.fused_score for x in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_no_disminuye_scores(self):
        """Los boosts son multiplicativos ≥ 1, nunca bajan el score."""
        r = Reranker()
        original = 0.6
        result = make_result(fused_score=original)
        ranked = r.rerank("test query", [result])
        assert ranked[0].fused_score >= original

    def test_un_resultado_retorna_un_resultado(self):
        r = Reranker()
        results = [make_result(fused_score=0.7)]
        ranked = r.rerank("query", results)
        assert len(ranked) == 1


# ---------------------------------------------------------------------------
# _tokenize
# ---------------------------------------------------------------------------

class TestTokenize:
    def test_minusculas(self):
        tokens = Reranker._tokenize("Dark Matter Detection")
        assert "dark" in tokens
        assert "Dark" not in tokens

    def test_elimina_stopwords(self):
        tokens = Reranker._tokenize("the impact of climate change")
        assert "the" not in tokens
        assert "of"  not in tokens
        assert "climate" in tokens
        assert "change"  in tokens

    def test_elimina_tokens_cortos(self):
        tokens = Reranker._tokenize("a b cc dark")
        assert "a"  not in tokens
        assert "b"  not in tokens
        assert "cc" not in tokens
        assert "dark" in tokens

    def test_elimina_puntuacion(self):
        tokens = Reranker._tokenize("quantum-computing, breakthroughs!")
        assert "quantum" in tokens
        assert "computing" in tokens

    def test_retorna_set(self):
        tokens = Reranker._tokenize("dark dark matter")
        assert isinstance(tokens, set)
        assert len(tokens) == 2  # deduplicado


# ---------------------------------------------------------------------------
# _extract_year_hint
# ---------------------------------------------------------------------------

class TestExtractYearHint:
    def test_sin_año_retorna_none(self):
        assert Reranker._extract_year_hint("dark matter detection") is None

    def test_año_unico(self):
        assert Reranker._extract_year_hint("articles from 2012") == 2012

    def test_rango_retorna_midpoint(self):
        result = Reranker._extract_year_hint("evolution from 2010 to 2013")
        assert result == 2012  # (2010+2013)/2 = 2011.5 → round = 2012

    def test_año_fuera_de_corpus_ignorado(self):
        # 2020 está fuera del rango CORPUS_YEAR_MIN-MAX (2010-2013)
        assert Reranker._extract_year_hint("articles from 2020") is None

    def test_año_limite_inferior(self):
        assert Reranker._extract_year_hint("data from 2010") == 2010

    def test_año_limite_superior(self):
        assert Reranker._extract_year_hint("data from 2013") == 2013


# ---------------------------------------------------------------------------
# _recency_boost
# ---------------------------------------------------------------------------

class TestRecencyBoost:
    def test_sin_year_hint_cero(self):
        r = Reranker()
        result = make_result(issue_date="2012-01-01")
        assert r._recency_boost(result, None) == 0.0

    def test_mismo_año_max_boost(self):
        from src.query.reranker import BOOST_RECENCY_MAX
        r = Reranker()
        result = make_result(issue_date="2012-06-01")
        boost = r._recency_boost(result, 2012)
        assert boost == BOOST_RECENCY_MAX

    def test_un_año_diferencia_mitad(self):
        from src.query.reranker import BOOST_RECENCY_MAX
        r = Reranker()
        result = make_result(issue_date="2011-01-01")
        boost = r._recency_boost(result, 2012)
        assert boost == BOOST_RECENCY_MAX * 0.5

    def test_dos_años_diferencia_cero(self):
        r = Reranker()
        result = make_result(issue_date="2010-01-01")
        boost = r._recency_boost(result, 2012)
        assert boost == 0.0

    def test_issue_date_vacia_cero(self):
        r = Reranker()
        result = make_result(issue_date="")
        assert r._recency_boost(result, 2012) == 0.0


# ---------------------------------------------------------------------------
# _concept_density_boost
# ---------------------------------------------------------------------------

class TestConceptDensityBoost:
    def test_sin_conceptos_cero(self):
        r = Reranker()
        result = make_result(concepts=[])
        tokens = {"dark", "matter"}
        assert r._concept_density_boost(result, tokens) == 0.0

    def test_sin_tokens_cero(self):
        r = Reranker()
        result = make_result(concepts=["Dark Matter", "Physics"])
        assert r._concept_density_boost(result, set()) == 0.0

    def test_cobertura_total_max_boost(self):
        from src.query.reranker import BOOST_CONCEPT_MAX
        r = Reranker()
        result = make_result(concepts=["dark matter", "detection"])
        tokens = {"dark", "matter", "detection"}
        boost = r._concept_density_boost(result, tokens)
        assert boost == BOOST_CONCEPT_MAX

    def test_cobertura_parcial(self):
        from src.query.reranker import BOOST_CONCEPT_MAX
        r = Reranker()
        result = make_result(concepts=["dark matter"])
        tokens = {"dark", "matter", "detection"}
        boost = r._concept_density_boost(result, tokens)
        # "dark" y "matter" coinciden, "detection" no → 2/3
        assert abs(boost - BOOST_CONCEPT_MAX * (2/3)) < 0.001


# ---------------------------------------------------------------------------
# _title_match_boost
# ---------------------------------------------------------------------------

class TestTitleMatchBoost:
    def test_sin_titulo_cero(self):
        r = Reranker()
        result = make_result(title="")
        tokens = {"dark", "matter"}
        assert r._title_match_boost(result, tokens) == 0.0

    def test_coincidencia_total(self):
        from src.query.reranker import BOOST_TITLE_MAX
        r = Reranker()
        result = make_result(title="Dark Matter Detection Experiments")
        tokens = {"dark", "matter", "detection"}
        boost = r._title_match_boost(result, tokens)
        assert boost == BOOST_TITLE_MAX

    def test_sin_coincidencia_cero(self):
        r = Reranker()
        result = make_result(title="Vaccine Development Challenges")
        tokens = {"quantum", "computing"}
        boost = r._title_match_boost(result, tokens)
        assert boost == 0.0

    def test_coincidencia_parcial(self):
        from src.query.reranker import BOOST_TITLE_MAX
        r = Reranker()
        result = make_result(title="Dark Matter and the Universe")
        tokens = {"dark", "matter", "detection"}
        boost = r._title_match_boost(result, tokens)
        # "dark" y "matter" coinciden, "detection" no → 2/3
        assert abs(boost - BOOST_TITLE_MAX * (2/3)) < 0.001


# ---------------------------------------------------------------------------
# Integración: rerank aplica todos los boosts
# ---------------------------------------------------------------------------

class TestRerankIntegration:
    def test_articulo_con_titulo_matching_sube(self):
        r = Reranker()
        # art-1: título relacionado con la query
        # art-2: título no relacionado
        art1 = make_result("art-1", title="Dark Matter Detection Experiments",
                           fused_score=0.5)
        art2 = make_result("art-2", title="Vaccine Development Challenges",
                           fused_score=0.5)
        ranked = r.rerank("dark matter detection", [art2, art1])
        assert ranked[0].article_id == "art-1"

    def test_año_en_query_boost_articulo_correcto(self):
        r = Reranker()
        art_2012 = make_result("art-2012", issue_date="2012-06-01", fused_score=0.5)
        art_2010 = make_result("art-2010", issue_date="2010-01-01", fused_score=0.5)
        ranked = r.rerank("Higgs boson discovery 2012", [art_2010, art_2012])
        assert ranked[0].article_id == "art-2012"
