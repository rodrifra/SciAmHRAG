"""
Prueba comparativa: HybridSearcher (bi-encoder) vs HybridSearcherCE (cross-encoder)
Uso:
    cd <repository root>
    source .venv/bin/activate
    python3 smoke_test.py            # ambos
    python3 smoke_test.py --bi-only  # solo bi-encoder
    python3 smoke_test.py --ce-only  # solo cross-encoder
    python3 smoke_test.py --rag      # RAG completo (retrieval CE + generation)
"""

import logging
import time
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

QUERY    = "Dark matter detection experiments"
TOP_K    = 5
CE_ONLY  = "--ce-only" in sys.argv
BI_ONLY  = "--bi-only" in sys.argv
RAG_MODE = "--rag"     in sys.argv


def print_results(results, label: str, elapsed: float):
    print(f"\n{'='*60}")
    print(f"{label}  ({elapsed:.2f}s)")
    print(f"{'='*60}")
    if not results:
        print("⚠️  Sin resultados")
        return
    for i, r in enumerate(results, 1):
        ce_line = f"     cross_score : {r.cross_score:.4f}\n" if hasattr(r, "cross_score") and r.cross_score else ""
        print(
            f"[{i}] {r.title}\n"
            f"     article_id  : {r.article_id}\n"
            f"     date        : {r.issue_date}\n"
            f"     authors     : {', '.join(r.authors) or '—'}\n"
            f"     qdrant_score: {r.qdrant_score:.4f}\n"
            f"{ce_line}"
            f"     graph_score : {r.graph_score:.4f}\n"
            f"     fused_score : {r.fused_score:.4f}\n"
            f"     concepts    : {r.concepts[:5]}\n"
            f"     chunk       : {r.chunk_content[:120].strip()!r}...\n"
        )
    print(f"Resultados: {len(results)}/{TOP_K}  |  Tiempo: {elapsed:.2f}s  (target <5s)")


def print_rag_response(response, elapsed: float):
    print(f"\n{'='*60}")
    print(f"RAG — Respuesta generada  ({elapsed:.2f}s total)")
    print(f"{'='*60}")
    print(f"\n{response.answer}\n")
    print(f"{'─'*60}")
    print("Fuentes:")
    for i, r in enumerate(response.results, 1):
        authors_str = ", ".join(r.authors) if r.authors else "—"
        print(f"  [{i}] {r.title}")
        print(f"       Scientific American — {r.issue_date} — {authors_str}")


def main():
    print(f"\nQuery: {QUERY!r}\n")

    # --rag: RAGPipeline lo orquesta todo internamente, sin instanciar nada más
    if RAG_MODE:
        from src.query.rag import RAGPipeline
        print(f"{'='*60}")
        print("RAG — generando respuesta con qwen3...")
        print(f"{'='*60}")
        pipeline = RAGPipeline()
        t0 = time.perf_counter()
        response = pipeline.query(QUERY, top_k=TOP_K)
        elapsed = time.perf_counter() - t0
        print_results(response.results, "CROSS-ENCODER (RAGPipeline)", elapsed)
        print_rag_response(response, elapsed)
        return

    from src.query.reranker import Reranker
    reranker = Reranker()

    if not CE_ONLY:
        from src.query.search import HybridSearcher
        searcher_bi = HybridSearcher()

        import src.db.qdrant as qdrant_mod
        vec = searcher_bi._embed(QUERY)
        raw_hits = qdrant_mod.search(vec, top_k=TOP_K * 4)
        """
        print(f"\n[DEBUG] Qdrant raw hits ({len(raw_hits)}):")
        for h in raw_hits:
            print(f"  score={h.score:.4f}  article_id={h.payload.get('article_id')}  emb_id={h.id}")
        """

        t0 = time.perf_counter()
        results_bi = searcher_bi.search(QUERY, top_k=TOP_K)
        results_bi = reranker.rerank(QUERY, results_bi)
        print_results(results_bi, "BI-ENCODER (search.py)", time.perf_counter() - t0)

    if not BI_ONLY:
        from src.query.search_crossencoder import HybridSearcherCE
        searcher_ce = HybridSearcherCE()
        t0 = time.perf_counter()
        results_ce = searcher_ce.search(QUERY, top_k=TOP_K)
        results_ce = reranker.rerank(QUERY, results_ce)
        print_results(results_ce, "CROSS-ENCODER (search_crossencoder.py)", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
