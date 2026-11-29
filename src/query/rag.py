"""
src/query/rag.py

Orquestador RAG: retrieval → rerank → generation.

Uso directo:
    from src.query.rag import RAGPipeline
    pipeline = RAGPipeline()
    answer, results = pipeline.query("Dark matter detection experiments")
"""

import logging
from dataclasses import dataclass

from src.query.search_crossencoder import HybridSearcherCE, SearchResult
from src.query.reranker import Reranker
from src.llm.ollama import generate_answer, generate_summary, generate_synthesis, generate_intent

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    query:   str
    answer:  str
    results: list[SearchResult]


class RAGPipeline:
    """
    Instanciar una vez, reusar. Carga modelos en __init__.

    V2: añadir mode="synthesis" que pasa artículos completos a generate_answer
        en lugar de solo el mejor chunk por artículo.
    """

    def __init__(self, top_k: int = 5) -> None:
        self._searcher = HybridSearcherCE()
        self._reranker = Reranker()
        self._top_k    = top_k
        logger.info("RAGPipeline ready (top_k=%d)", top_k)

    def query(
        self,
        query:    str,
        top_k:    int | None  = None,
        filters:  dict | None = None,
        think:    bool        = False,
        stream:   bool        = False,
        language: str         = "en",
    ):
        k = top_k or self._top_k

        # 1. Retrieval + rerank
        results = self._searcher.search(query, top_k=k, filters=filters)
        results = self._reranker.rerank(query, results)

        # 2. Generation (str o generator según stream)
        answer = generate_answer(query, results, think=think, stream=stream, language=language)

        if not stream:
            logger.info("RAG query=%r  results=%d  answer_len=%d",
                        query[:60], len(results), len(answer))

        return RAGResponse(query=query, answer=answer, results=results)

    def summarize_article(
        self,
        article_id: str,
        think:    bool = False,
        stream:   bool = False,
        language: str  = "en",
    ):
        """
        Resumen de un artículo completo. Fetch directo a PostgreSQL, sin búsqueda.
        stream=False → str | stream=True → generator
        """
        meta = self._searcher.fetch_all_chunks(article_id)
        if not meta:
            return f"Article {article_id} not found."

        return generate_summary(
            article_id=article_id,
            chunks=meta["chunks"],
            title=meta["title"],
            authors=meta["authors"],
            issue_date=meta["issue_date"],
            think=think,
            stream=stream,
            language=language,
        )

    def synthesize(
        self,
        article_ids: list[str],
        query:    str               = "",
        labels:   dict[str, int] | None = None,
        think:    bool              = False,
        stream:   bool              = False,
        language: str               = "en",
    ):
        """
        Síntesis comparativa de varios artículos completos.
        stream=False → str | stream=True → generator
        """
        articles = {}
        for aid in article_ids:
            meta = self._searcher.fetch_all_chunks(aid)
            if meta:
                articles[aid] = meta
            else:
                logger.warning("synthesize: article_id %s not found, skipping", aid)

        if not articles:
            return "None of the requested articles were found."

        return generate_synthesis(
            query=query, articles=articles, labels=labels,
            think=think, stream=stream, language=language,
        )

    def interpret(self, user_message: str, available_articles: list[dict]) -> dict:
        """
        Interpreta la intención del usuario en lenguaje natural.
        Delega a generate_intent — retorna dict de acción.
        """
        return generate_intent(user_message, available_articles)
