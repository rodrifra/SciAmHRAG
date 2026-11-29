"""
smoke_test_summary.py

Prueba manual de RAGPipeline.summarize_article() y RAGPipeline.synthesize().

Uso:
    cd <repository root>
    source .venv/bin/activate
    python3 smoke_test_summary.py [--summarize] [--synthesize] [--all]

Sin flags: ejecuta todo.
"""

import argparse
import logging
import sys
import time

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)

ARTICLE_1 = "sciam_2010_10_the_elusive_theory_of_everything"
ARTICLE_2 = "sciam_2010_11_dr_unification"
ARTICLE_3 = "sciam_2011_07_bad_boy_of_physics"

SYNTHESIS_QUERY = "unified field theory and approaches to a theory of everything"


def _sep(title: str) -> None:
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print('═' * 60)


def test_summarize(pipeline) -> None:
    for article_id in [ARTICLE_1, ARTICLE_2, ARTICLE_3]:
        _sep(f"SUMMARIZE — {article_id}")
        t0 = time.perf_counter()
        result = pipeline.summarize_article(article_id)
        elapsed = time.perf_counter() - t0
        print(f"[{elapsed:.1f}s]\n")
        print(result)


def test_synthesize(pipeline) -> None:
    _sep(f"SYNTHESIZE — {len([ARTICLE_1, ARTICLE_2, ARTICLE_3])} articles")
    print(f"Query: {SYNTHESIS_QUERY}\n")
    t0 = time.perf_counter()
    result = pipeline.synthesize(
        article_ids=[ARTICLE_1, ARTICLE_2, ARTICLE_3],
        query=SYNTHESIS_QUERY,
    )
    elapsed = time.perf_counter() - t0
    print(f"[{elapsed:.1f}s]\n")
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize",  action="store_true")
    parser.add_argument("--synthesize", action="store_true")
    parser.add_argument("--all",        action="store_true")
    args = parser.parse_args()

    run_summarize  = args.summarize  or args.all or not any([args.summarize, args.synthesize])
    run_synthesize = args.synthesize or args.all or not any([args.summarize, args.synthesize])

    print("Loading RAGPipeline (models + DB connections)...")
    t0 = time.perf_counter()
    from src.query.rag import RAGPipeline
    pipeline = RAGPipeline()
    print(f"Ready in {time.perf_counter() - t0:.1f}s\n")

    if run_summarize:
        test_summarize(pipeline)

    if run_synthesize:
        test_synthesize(pipeline)

    print("\nDone.")


if __name__ == "__main__":
    main()
