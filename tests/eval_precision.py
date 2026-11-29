"""
tests/eval_precision.py

Evaluación con dos métricas separadas:

  P@5 restringido   — solo queries donde corpus_covers=True
                      mide calidad real del sistema de retrieval
  Cobertura corpus  — % queries con al menos 1 resultado relevante
                      mide qué parte del test set es evaluable

Flujo por query:
  1. Búsqueda con HybridSearcherCE
  2. LLM (Qwen3) juzga relevancia de cada resultado
  3. Confirmación humana opcional (Enter=aceptar, s/n=override, v=ver chunks)
  4. Resumen final con ambas métricas

Uso:
    cd <repository root>
    source .venv/bin/activate
    python3 tests/eval_precision.py                             # LLM only (default)
    python3 tests/eval_precision.py --human                     # revisión humana
    python3 tests/eval_precision.py --query "Dark matter detection"
    python3 tests/eval_precision.py --all                       # incluye queries corpus_covers=False
    python3 tests/eval_precision.py --w-cross 0.3 --w-graph 0.3 --w-qdrant 0.4
    python3 tests/eval_precision.py --collapse 0.15
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import OLLAMA_HOST, OLLAMA_MODEL_MAIN, PIPELINE_TIMEOUT_SEC
from src.query.search_crossencoder import HybridSearcherCE, SearchResult
from src.query.reranker import Reranker

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
from tests.queries_test import TEST_QUERIES, TARGET_PRECISION_AT_5, MAX_RESPONSE_TIME_SEC

TOP_K      = 5
LLM_ONLY    = "--human" not in sys.argv  # por defecto LLM only; --human activa revisión humana
INCLUDE_ALL = "--all"   in sys.argv      # incluir corpus_covers=False
SINGLE_Q   = next((sys.argv[i+1] for i, a in enumerate(sys.argv) if a == "--query"), None)

def _get_float_arg(name: str) -> float | None:
    """Extrae --name VALUE de sys.argv. Retorna None si no está."""
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            try:
                return float(sys.argv[i + 1])
            except ValueError:
                print(f"ERROR: valor inválido para {name}: {sys.argv[i + 1]!r}", file=sys.stderr)
                sys.exit(1) 
    # Detectar variante con un solo guión: -w-cross, -w-graph, etc.
    if a.startswith("-") and not a.startswith("--") and a[1:] == name[2:]:
        print(f"ERROR: parámetro mal formado {a!r} — usa {name}", file=sys.stderr)
        sys.exit(1)
    return None

W_CROSS_ARG            = _get_float_arg("--w-cross")
W_GRAPH_ARG            = _get_float_arg("--w-graph")
W_QDRANT_ARG           = _get_float_arg("--w-qdrant")
COLLAPSE_THRESHOLD_ARG = _get_float_arg("--collapse")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

def _weight_suffix() -> str:
    parts = []
    if W_CROSS_ARG            is not None: parts.append(f"wc{W_CROSS_ARG}")
    if W_GRAPH_ARG            is not None: parts.append(f"wg{W_GRAPH_ARG}")
    if W_QDRANT_ARG           is not None: parts.append(f"wq{W_QDRANT_ARG}")
    if COLLAPSE_THRESHOLD_ARG is not None: parts.append(f"ct{COLLAPSE_THRESHOLD_ARG}")
    return ("_" + "_".join(parts)) if parts else ""

RESULTS_PATH = Path(__file__).parent / f"eval_results-{timestamp}{_weight_suffix()}.json"


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

def llm_judge(query: str, result: SearchResult) -> tuple[bool, str]:
    prompt = (
        "You are a scientific relevance judge.\n"
        "Given a search query and a retrieved article, decide if the article is "
        "RELEVANT or NOT RELEVANT to the query.\n\n"
        "An article is RELEVANT if it directly addresses the topic of the query, "
        "contains substantial information about it, or is closely related.\n"
        "An article is NOT RELEVANT if it only shares superficial keywords or "
        "is about a different topic.\n\n"
        f"Query: {query}\n\n"
        f"Article title: {result.title}\n"
        f"Article concepts: {', '.join(result.concepts[:10])}\n"
        f"Article excerpt: {result.chunk_content[:300]}\n\n"
        "Respond ONLY with a JSON object, no preamble, no markdown:\n"
        '{"relevant": true/false, "reason": "one sentence explanation"}'
    )

    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model":  OLLAMA_MODEL_MAIN,
                "prompt": "/no_think\n" + prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_ctx": 4096},
            },
            timeout=60,
        )
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        return bool(data.get("relevant", False)), data.get("reason", "")
    except Exception as e:
        logger.warning("LLM judge failed: %s", e)
        return False, f"ERROR: {e}"


# ---------------------------------------------------------------------------
# Interactive evaluation
# ---------------------------------------------------------------------------

def ask_human(result: SearchResult, llm_relevant: bool, llm_reason: str) -> bool:
    verdict = "RELEVANTE" if llm_relevant else "NO RELEVANTE"
    color   = "\033[92m" if llm_relevant else "\033[91m"
    reset   = "\033[0m"
    print(f"     LLM: {color}{verdict}{reset} — {llm_reason}")

    if LLM_ONLY:
        return llm_relevant

    while True:
        user = input(
            "     ¿Confirmas? [Enter=sí / s=relevante / n=no relevante / v=ver chunks]: "
        ).strip().lower()

        if user == "v":
            import src.db.postgres as pg
            with pg.get_cursor(dict_cursor=True) as cur:
                cur.execute(
                    """SELECT c.content FROM chunks c
                       JOIN articles a ON c.article_id = a.id
                       WHERE a.article_id = %s
                       ORDER BY c.chunk_order""",
                    (result.article_id,)
                )
                rows = cur.fetchall()
                full_text = " ".join(r["content"] for r in rows[:5])
                print(f"\n     PRIMEROS CHUNKS:\n     {full_text[:1000]}\n")
            continue

        if user == "":
            return llm_relevant
        elif user == "s":
            return True
        elif user == "n":
            return False
        else:
            return llm_relevant


# ---------------------------------------------------------------------------
# Single query evaluation
# ---------------------------------------------------------------------------

def evaluate_query(
    query:         str,
    category:      str,
    corpus_covers: bool,
    searcher:      HybridSearcherCE,
    reranker:      Reranker,
) -> dict:
    coverage_tag = "" if corpus_covers else "  \033[33m[corpus no cubre]\033[0m"
    print(f"\n{'─'*60}")
    print(f"[{category.upper()}] {query}{coverage_tag}")
    print(f"{'─'*60}")

    t0      = time.perf_counter()
    results = searcher.search(
        query,
        top_k=TOP_K,
        w_cross=W_CROSS_ARG,
        w_graph=W_GRAPH_ARG,
        w_qdrant=W_QDRANT_ARG,
        collapse_threshold=COLLAPSE_THRESHOLD_ARG,
    )
    results = reranker.rerank(query, results)
    elapsed = time.perf_counter() - t0

    if not results:
        print("  ⚠️  Sin resultados")
        return {
            "query":         query,
            "category":      category,
            "corpus_covers": corpus_covers,
            "elapsed":       elapsed,
            "results":       [],
            "precision_human": 0.0,
            "precision_llm":   0.0,
            "has_relevant":    False,
            "agreement":       1.0,
            "time_ok":         elapsed <= MAX_RESPONSE_TIME_SEC,
        }

    judgments = []
    for i, r in enumerate(results, 1):
        print(f"\n  [{i}] {r.title}")
        print(f"       {r.article_id}  |  {r.issue_date}  |  score={r.fused_score:.4f}")
        print(f"       concepts: {', '.join(r.concepts[:10]) or '—'}")
        print(f"       chunk: {r.chunk_content[:150].strip()!r}...")

        llm_rel, llm_reason = llm_judge(query, r)
        human_rel = ask_human(r, llm_rel, llm_reason)

        judgments.append({
            "rank":           i,
            "article_id":     r.article_id,
            "title":          r.title,
            "fused_score":    round(r.fused_score, 4),
            "qdrant_score":   round(r.qdrant_score, 4),
            "cross_score":    round(r.cross_score, 4),
            "graph_score":    round(r.graph_score, 4),
            "llm_relevant":   llm_rel,
            "llm_reason":     llm_reason,
            "human_relevant": human_rel,
        })

    relevant_human = sum(1 for j in judgments if j["human_relevant"])
    relevant_llm   = sum(1 for j in judgments if j["llm_relevant"])
    k              = len(judgments)
    p_human        = relevant_human / k
    p_llm          = relevant_llm   / k
    agreement      = sum(1 for j in judgments if j["llm_relevant"] == j["human_relevant"]) / k
    has_relevant   = relevant_human > 0

    time_ok  = elapsed <= MAX_RESPONSE_TIME_SEC
    p_color  = "\033[92m" if p_human >= TARGET_PRECISION_AT_5 else "\033[91m"
    reset    = "\033[0m"

    print(f"\n  Precision@{k} (humano): {p_color}{p_human:.2f}{reset}  "
          f"| LLM: {p_llm:.2f}  "
          f"| Concordancia: {agreement:.2f}  "
          f"| Tiempo: {elapsed:.2f}s {'✓' if time_ok else '✗'}")

    return {
        "query":           query,
        "category":        category,
        "corpus_covers":   corpus_covers,
        "elapsed":         round(elapsed, 3),
        "results_count":   k,
        "judgments":       judgments,
        "precision_human": round(p_human, 4),
        "precision_llm":   round(p_llm, 4),
        "has_relevant":    has_relevant,
        "agreement":       round(agreement, 4),
        "time_ok":         time_ok,
    }


# ---------------------------------------------------------------------------
# Summary — dos métricas separadas
# ---------------------------------------------------------------------------

def print_summary(all_results: list[dict]) -> None:
    print(f"\n{'='*60}")
    print("RESUMEN FINAL")
    print(f"{'='*60}")

    covered     = [r for r in all_results if r["corpus_covers"]]
    not_covered = [r for r in all_results if not r["corpus_covers"]]

    # --- Cobertura de corpus ---
    total_queries   = len(all_results)
    n_covered       = len(covered)
    corpus_coverage = n_covered / total_queries if total_queries else 0.0

    # % queries con al menos 1 resultado relevante (de las cubiertas)
    has_relevant_covered = sum(1 for r in covered if r["has_relevant"])
    retrieval_coverage   = has_relevant_covered / n_covered if n_covered else 0.0

    print(f"\n  COBERTURA DE CORPUS")
    print(f"  {'─'*40}")
    print(f"  Queries totales:          {total_queries}")
    print(f"  Corpus cubre:             {n_covered} / {total_queries}  ({corpus_coverage:.0%})")
    if not_covered:
        print(f"  No cubiertas (excluidas): {len(not_covered)}")
        for r in not_covered:
            print(f"    · [{r['category']}] {r['query']}")
    print(f"  Con ≥1 resultado relevante (sobre cubiertas): "
          f"{has_relevant_covered}/{n_covered}  ({retrieval_coverage:.0%})")

    # --- P@5 restringido por categoría ---
    print(f"\n  P@5 RESTRINGIDO (corpus_covers=True)")
    print(f"  {'─'*40}")

    by_category: dict[str, list] = {}
    for r in covered:
        by_category.setdefault(r["category"], []).append(r)

    total_human_vals = []
    total_llm_vals   = []

    for cat, results in by_category.items():
        p_human = sum(r["precision_human"] for r in results) / len(results)
        p_llm   = sum(r["precision_llm"]   for r in results) / len(results)
        agree   = sum(r["agreement"]        for r in results) / len(results)
        color   = "\033[92m" if p_human >= TARGET_PRECISION_AT_5 else "\033[91m"
        reset   = "\033[0m"
        print(f"  {cat:<12}  P@5={color}{p_human:.2f}{reset}  LLM={p_llm:.2f}  "
              f"concordancia={agree:.2f}  (n={len(results)})")
        total_human_vals.extend(r["precision_human"] for r in results)
        total_llm_vals.extend(r["precision_llm"]     for r in results)

    global_human = sum(total_human_vals) / len(total_human_vals) if total_human_vals else 0.0
    global_llm   = sum(total_llm_vals)   / len(total_llm_vals)   if total_llm_vals   else 0.0
    global_agree = sum(r["agreement"] for r in covered) / len(covered) if covered else 0.0

    target_color = "\033[92m" if global_human >= TARGET_PRECISION_AT_5 else "\033[91m"
    reset = "\033[0m"

    print(f"\n  {'GLOBAL':<12}  P@5={target_color}{global_human:.2f}{reset}  "
          f"LLM={global_llm:.2f}  concordancia={global_agree:.2f}  "
          f"(n={len(covered)})")
    print(f"  Target P@5: {TARGET_PRECISION_AT_5:.2f}  "
          f"{'✓ CUMPLIDO' if global_human >= TARGET_PRECISION_AT_5 else '✗ NO CUMPLIDO'}")

    # --- Queries lentas ---
    slow = [r["query"] for r in all_results if not r["time_ok"]]
    if slow:
        print(f"\n  ⚠️  Queries lentas (>{MAX_RESPONSE_TIME_SEC}s):")
        for q in slow:
            print(f"     - {q}")

    # --- Info adicional: P@5 global contaminado (para referencia) ---
    if not_covered and INCLUDE_ALL:
        all_human = sum(r["precision_human"] for r in all_results) / len(all_results)
        print(f"\n  P@5 global (todas, contaminado): {all_human:.2f}  "
              f"[incluye {len(not_covered)} queries sin cobertura]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"\n{'='*60}")
    print(f"EVALUACIÓN PRECISION@5 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Modelo: cross-encoder + Qwen3 judge")
    print(f"Modo: {'humano + LLM' if not LLM_ONLY else 'LLM only'}")
    active = {
        "w_cross":            W_CROSS_ARG,
        "w_graph":            W_GRAPH_ARG,
        "w_qdrant":           W_QDRANT_ARG,
        "collapse_threshold": COLLAPSE_THRESHOLD_ARG,
    }
    non_default = {k: v for k, v in active.items() if v is not None}
    if non_default:
        print(f"Pesos activos: {non_default}")
    else:
        print(f"Pesos: defaults (w_cross=0.8, w_graph=0.2, w_qdrant=0.0, collapse=0.1)")
    if not INCLUDE_ALL:
        print(f"Queries: solo corpus_covers=True  (usa --all para incluir todas)")
    print(f"{'='*60}")

    searcher = HybridSearcherCE()
    reranker = Reranker()

    if SINGLE_Q:
        queries = [{"query": SINGLE_Q, "category": "manual", "corpus_covers": True}]
    else:
        queries = [
            {"query": q["query"], "category": cat, "corpus_covers": q["corpus_covers"]}
            for cat, qs in TEST_QUERIES.items()
            for q in qs
            if INCLUDE_ALL or q["corpus_covers"]
        ]

    all_results = []
    for q in queries:
        result = evaluate_query(
            query         = q["query"],
            category      = q["category"],
            corpus_covers = q["corpus_covers"],
            searcher      = searcher,
            reranker      = reranker,
        )
        all_results.append(result)

    print_summary(all_results)

    output = {
        "timestamp":          datetime.now().isoformat(),
        "model":              "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "llm_judge":          OLLAMA_MODEL_MAIN,
        "top_k":              TOP_K,
        "include_all":        INCLUDE_ALL,
        "w_cross":            W_CROSS_ARG,
        "w_graph":            W_GRAPH_ARG,
        "w_qdrant":           W_QDRANT_ARG,
        "collapse_threshold": COLLAPSE_THRESHOLD_ARG,
        "queries":            all_results,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\n  Resultados guardados en: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
