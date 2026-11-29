#!/usr/bin/env python3
"""
src/pipeline/relation_extractor.py
Extrae relaciones CONTRADICTS/SUPPORTS entre artículos con conceptos compartidos.

Flujo:
  1. Obtiene pares candidatos desde FalkorDB (shared_concepts >= min_shared)
  2. Para cada par: recupera top chunks de cada artículo desde PostgreSQL
  3. Llama a Qwen3: clasifica CONTRADICTS / SUPPORTS / NEUTRAL + confidence
  4. Si confidence >= threshold y no es NEUTRAL → persiste en FalkorDB

Modos:
  Sin args              → bulk completo (todos los pares candidatos)
  --year YYYY           → artículos del año contra el resto del corpus
  --year YYYY --stem ST → artículos de esa revista (PDF stem) contra el resto
  --dry-run             → sin escribir en FalkorDB
  --min-shared N        → mínimo conceptos compartidos (default: 3)
  --confidence N        → threshold confidence (default: 0.7)

Uso:
  cd <repository root>
  source .venv/bin/activate
  python3 src/pipeline/relation_extractor.py
  python3 src/pipeline/relation_extractor.py --year 2014
  python3 src/pipeline/relation_extractor.py --year 2014 --stem 0101
  python3 src/pipeline/relation_extractor.py --dry-run --min-shared 2
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from src.db.postgres import get_chunks_for_article, list_articles, list_articles_by_stem, close_pool
from src.db.falkordb import get_graph, link_contradicts, link_supports, close_client
from src.llm.ollama import _call, health_check

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

RELATION_PROMPT = """You are a scientific fact-checker comparing two articles.

Given the text of two scientific articles, determine if they CONTRADICT each other,
SUPPORT each other, or are NEUTRAL (unrelated findings, different topics, or no clear relationship).

DEFINITIONS:
- CONTRADICT: articles present conflicting data, opposing conclusions, or mutually exclusive claims about the same phenomenon.
- SUPPORT: articles present corroborating data, converging conclusions, or complementary evidence for the same claim.
- NEUTRAL: articles share a topic area but do not directly contradict or support each other.

Return ONLY a JSON object, no explanation, no markdown:
{{"relation": "CONTRADICTS" | "SUPPORTS" | "NEUTRAL", "confidence": 0.0-1.0, "reason": "<one sentence>"}}

Article A: {title_a} ({date_a})
{text_a}

---

Article B: {title_b} ({date_b})
{text_b}
"""

# ---------------------------------------------------------------------------
# FalkorDB — obtener pares candidatos
# ---------------------------------------------------------------------------

def get_candidate_pairs(min_shared: int, ontology_filter: bool = True) -> list[tuple[str, str, int]]:
    """
    Retorna lista de (article_id_a, article_id_b, shared_concepts)
    para pares con conceptos compartidos >= min_shared.
    Solo pares donde a < b (sin duplicados).
    Si ontology_filter=True, exige que al menos un concepto compartido
    pertenezca a la misma OntologyClass (vía INSTANCE_OF).
    """
    if ontology_filter:
        q = """
            MATCH (a:Article)-[:ABOUT|DISCUSSES]->(c:ScientificConcept)<-[:ABOUT|DISCUSSES]-(b:Article)
            WHERE a.article_id < b.article_id
            WITH a, b, count(c) AS shared
            WHERE shared >= $min_shared
            MATCH (a)-[:ABOUT|DISCUSSES]->(c2:ScientificConcept)-[:INSTANCE_OF]->(oc:OntologyClass)
                  <-[:INSTANCE_OF]-(c3:ScientificConcept)<-[:ABOUT|DISCUSSES]-(b)
            WITH a, b, shared
            RETURN a.article_id, b.article_id, shared
            ORDER BY shared DESC
        """
    else:
        q = """
            MATCH (a:Article)-[:ABOUT|DISCUSSES]->(c:ScientificConcept)<-[:ABOUT|DISCUSSES]-(b:Article)
            WHERE a.article_id < b.article_id
            WITH a, b, count(c) AS shared
            WHERE shared >= $min_shared
            RETURN a.article_id, b.article_id, shared
            ORDER BY shared DESC
        """
    result = get_graph().query(q, {"min_shared": min_shared})
    return [(r[0], r[1], r[2]) for r in result.result_set]


def get_candidate_pairs_for_articles(article_ids: list[str], min_shared: int, ontology_filter: bool = True) -> list[tuple[str, str, int]]:
    """
    Pares donde al menos uno de los artículos está en article_ids.
    Para modo --year y --stem: nuevos artículos contra el corpus existente.
    Si ontology_filter=True, exige que al menos un concepto compartido
    pertenezca a la misma OntologyClass (vía INSTANCE_OF).
    """
    if ontology_filter:
        q = """
            MATCH (a:Article)-[:ABOUT|DISCUSSES]->(c:ScientificConcept)<-[:ABOUT|DISCUSSES]-(b:Article)
            WHERE a.article_id < b.article_id
              AND (a.article_id IN $ids OR b.article_id IN $ids)
            WITH a, b, count(c) AS shared
            WHERE shared >= $min_shared
            MATCH (a)-[:ABOUT|DISCUSSES]->(c2:ScientificConcept)-[:INSTANCE_OF]->(oc:OntologyClass)
                  <-[:INSTANCE_OF]-(c3:ScientificConcept)<-[:ABOUT|DISCUSSES]-(b)
            WITH a, b, shared
            RETURN a.article_id, b.article_id, shared
            ORDER BY shared DESC
        """
    else:
        q = """
            MATCH (a:Article)-[:ABOUT|DISCUSSES]->(c:ScientificConcept)<-[:ABOUT|DISCUSSES]-(b:Article)
            WHERE a.article_id < b.article_id
              AND (a.article_id IN $ids OR b.article_id IN $ids)
            WITH a, b, count(c) AS shared
            WHERE shared >= $min_shared
            RETURN a.article_id, b.article_id, shared
            ORDER BY shared DESC
        """
    result = get_graph().query(q, {"ids": article_ids, "min_shared": min_shared})
    return [(r[0], r[1], r[2]) for r in result.result_set]


def relation_exists(article_id_a: str, article_id_b: str) -> bool:
    """Comprueba si ya existe CONTRADICTS o SUPPORTS entre el par (en cualquier dirección)."""
    q = """
        MATCH (a:Article {article_id: $id_a})-[r:CONTRADICTS|SUPPORTS]-(b:Article {article_id: $id_b})
        RETURN count(r)
    """
    result = get_graph().query(q, {"id_a": article_id_a, "id_b": article_id_b})
    return result.result_set[0][0] > 0


# ---------------------------------------------------------------------------
# PostgreSQL — obtener texto del artículo
# ---------------------------------------------------------------------------

def get_article_text(article: dict, max_chunks: int = 5) -> str:
    """Reconstruye texto desde los primeros N chunks del artículo."""
    chunks = get_chunks_for_article(article["id"])
    if not chunks:
        return ""
    selected = sorted(chunks, key=lambda c: c["chunk_order"])[:max_chunks]
    return "\n\n".join(c["content"] for c in selected)


# ---------------------------------------------------------------------------
# LLM — clasificación de relación
# ---------------------------------------------------------------------------

def classify_relation(
    article_a: dict,
    text_a: str,
    article_b: dict,
    text_b: str,
) -> dict:
    """
    Llama a Qwen3 para clasificar la relación entre dos artículos.
    Retorna dict con keys: relation, confidence, reason.
    """
    prompt = RELATION_PROMPT.format(
        title_a=article_a.get("title", article_a["article_id"]),
        date_a=str(article_a.get("issue_date", "")),
        text_a=text_a[:3000],
        title_b=article_b.get("title", article_b["article_id"]),
        date_b=str(article_b.get("issue_date", "")),
        text_b=text_b[:3000],
    )

    try:
        raw = _call(
            prompt,
            model=config.OLLAMA_MODEL_CLEAN,
            think=False,
            temperature=0.0,
            timeout=120,
            num_ctx=8192,
        )
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        data = json.loads(clean)
        return {
            "relation":   data.get("relation", "NEUTRAL").upper(),
            "confidence": float(data.get("confidence", 0.0)),
            "reason":     data.get("reason", ""),
        }
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        log.error("  Parse error clasificación: %s — raw: %s", e, raw[:200] if 'raw' in dir() else "")
        return {"relation": "NEUTRAL", "confidence": 0.0, "reason": "parse error"}
    except Exception as e:
        log.error("  Ollama error: %s", e)
        return {"relation": "NEUTRAL", "confidence": 0.0, "reason": str(e)}


# ---------------------------------------------------------------------------
# Orquestador
# ---------------------------------------------------------------------------

def run(
    year: int = None,
    stem: str = None,
    dry_run: bool = False,
    min_shared: int = 3,
    confidence_threshold: float = 0.7,
    ontology_filter: bool = True,
    dry_run_log: str = None,
) -> None:
    if not health_check():
        log.error("Ollama no disponible")
        sys.exit(1)

    # Abrir log de dry-run si se pide
    dry_run_file = None
    if dry_run and dry_run_log:
        dry_run_file = open(dry_run_log, "w", encoding="utf-8")
        dry_run_file.write("article_a\tarticle_b\tshared\trelation\tconfidence\treason\n")
        log.info("Dry-run log: %s", dry_run_log)

    # 1. Determinar pares candidatos
    if year is None:
        log.info("Modo bulk — pares con shared_concepts >= %d | ontology_filter=%s", min_shared, ontology_filter)
        pairs = get_candidate_pairs(min_shared, ontology_filter=ontology_filter)
    else:
        if stem:
            articles_scope = list_articles_by_stem(year=year, stem=stem)
            log.info("Modo stem — año=%d stem=%s → %d artículos | ontology_filter=%s", year, stem, len(articles_scope), ontology_filter)
        else:
            articles_scope = list_articles(year=year)
            articles_scope = [a for a in articles_scope if a["processing_status"] == "completed"]
            log.info("Modo año — año=%d → %d artículos | ontology_filter=%s", year, len(articles_scope), ontology_filter)

        if not articles_scope:
            log.warning("Sin artículos para el filtro dado")
            return

        scope_ids = [a["article_id"] for a in articles_scope]
        pairs = get_candidate_pairs_for_articles(scope_ids, min_shared, ontology_filter=ontology_filter)

    log.info("Pares candidatos: %d", len(pairs))

    if not pairs:
        log.info("Sin pares candidatos con min_shared=%d", min_shared)
        return

    # 2. Construir índice article_id → article dict desde PostgreSQL
    all_articles_list = list_articles()
    article_index = {a["article_id"]: a for a in all_articles_list}

    # 3. Procesar pares
    stats = {"contradicts": 0, "supports": 0, "neutral": 0, "skipped": 0, "errors": 0}

    for i, (id_a, id_b, shared) in enumerate(pairs, 1):
        log.info("[%d/%d] %s ↔ %s (shared=%d)", i, len(pairs), id_a[:40], id_b[:40], shared)

        # Idempotencia
        if relation_exists(id_a, id_b):
            log.info("  SKIP — relación ya existe")
            stats["skipped"] += 1
            continue

        art_a = article_index.get(id_a)
        art_b = article_index.get(id_b)
        if not art_a or not art_b:
            log.warning("  Artículo no encontrado en PostgreSQL — skip")
            stats["errors"] += 1
            continue

        text_a = get_article_text(art_a)
        text_b = get_article_text(art_b)
        if not text_a or not text_b:
            log.warning("  Sin chunks — skip")
            stats["errors"] += 1
            continue

        result = classify_relation(art_a, text_a, art_b, text_b)
        relation   = result["relation"]
        confidence = result["confidence"]
        reason     = result["reason"]

        log.info("  → %s (conf=%.2f) %s", relation, confidence, reason[:80])

        if relation == "NEUTRAL" or confidence < confidence_threshold:
            stats["neutral"] += 1
            continue

        if not dry_run:
            if relation == "CONTRADICTS":
                link_contradicts(id_a, id_b, confidence)
                stats["contradicts"] += 1
            elif relation == "SUPPORTS":
                link_supports(id_a, id_b, confidence)
                stats["supports"] += 1
        else:
            log.info("  [DRY RUN] persistiría: %s conf=%.2f", relation, confidence)
            if relation in ("CONTRADICTS", "SUPPORTS"):
                if relation == "CONTRADICTS":
                    stats["contradicts"] += 1
                else:
                    stats["supports"] += 1
            if dry_run_file:
                dry_run_file.write(f"{id_a}\t{id_b}\t{shared}\t{relation}\t{confidence:.2f}\t{reason}\n")
                dry_run_file.flush()

    if dry_run_file:
        dry_run_file.close()

    log.info(
        "Completado%s — CONTRADICTS: %d | SUPPORTS: %d | NEUTRAL/bajo conf: %d | skipped: %d | errores: %d",
        " [DRY RUN]" if dry_run else "",
        stats["contradicts"], stats["supports"], stats["neutral"],
        stats["skipped"], stats["errors"],
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Extrae relaciones CONTRADICTS/SUPPORTS entre artículos")
    cli.add_argument("--year",        type=int,   help="Filtrar por año")
    cli.add_argument("--stem",        type=str,   help="Filtrar por stem del PDF (requiere --year)")
    cli.add_argument("--min-shared",  type=int,   default=3,   help="Mínimo conceptos compartidos (default: 3)")
    cli.add_argument("--confidence",  type=float, default=0.7, help="Threshold de confidence (default: 0.7)")
    cli.add_argument("--dry-run",            action="store_true", help="Sin escribir en FalkorDB")
    cli.add_argument("--dry-run-log",        type=str, default=None, help="Fichero TSV con resultados del dry-run")
    cli.add_argument("--sin-ontology-filter", action="store_true",  help="Desactivar filtro ontológico (por defecto activo)")
    args = cli.parse_args()

    if args.stem and not args.year:
        cli.error("--stem requiere --year")

    try:
        run(
            year=args.year,
            stem=args.stem,
            dry_run=args.dry_run,
            min_shared=args.min_shared,
            confidence_threshold=args.confidence,
            ontology_filter=not args.sin_ontology_filter,
            dry_run_log=args.dry_run_log,
        )
    finally:
        close_pool()
        close_client()
