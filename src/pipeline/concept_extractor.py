"""
src/pipeline/concept_extractor.py
Extracción de conceptos científicos con Qwen3 → FalkorDB.

Flujo:
  1. Lee artículos PostgreSQL con processing_status = 'completed'
  2. Para cada artículo, recupera chunks y reconstruye texto
  3. Llama a Qwen3 (ollama.py) para extraer conceptos y relaciones
  4. Carga nodos/relaciones en FalkorDB (falkordb.py)
  5. Idempotente: skippea artículos ya presentes en FalkorDB

Uso:
  python3 concept_extractor.py                  # corpus completo
  python3 concept_extractor.py --year 2010      # solo un año
  python3 concept_extractor.py --article-id sciam_2010_01_looking_for_life_in_the_multiverse
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from ontology_config import ONTOLOGY_CLASSES, ALIAS_MAP
from src.db.postgres import get_chunks_for_article, get_article_by_article_id, list_articles, close_pool
from src.db.falkordb import (
    get_graph, upsert_article, upsert_author, upsert_concept,
    link_written_by, link_about, link_discusses, link_primary_area,
    link_relates_to, link_subtopic_of, graph_stats, close_client,
)
from src.llm.ollama import extract_concepts, health_check

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# Clases válidas de la ontología — debe coincidir con OntologyClass en FalkorDB
RELATION_MAP = {
    "about":            link_about,
    "discusses":        link_discusses,
    "has_primary_area": link_primary_area,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _article_in_falkor(article_id: str) -> bool:
    """Comprueba si el artículo ya tiene nodo en FalkorDB."""
    result = get_graph().query(
        "MATCH (a:Article {article_id: $article_id}) RETURN count(a)",
        {"article_id": article_id}
    )
    return result.result_set[0][0] > 0


def _reconstruct_text(chunks: list[dict], max_tokens: int = 6000) -> str:
    """
    Reconstruye texto del artículo desde chunks ordenados.
    Limita a max_tokens palabras aproximadas para no saturar el contexto de Qwen3.
    """
    parts = []
    total = 0
    for chunk in sorted(chunks, key=lambda c: c["chunk_order"]):
        parts.append(chunk["content"])
        total += chunk["token_count"]
        if total >= max_tokens:
            log.debug("Texto truncado a %d tokens para extracción", total)
            break
    return "\n\n".join(parts)


def _parse_concepts_response(raw: str) -> dict:
    """
    Parsea la respuesta JSON de Qwen3.
    Retorna dict con 'concepts' y 'concept_relations', o vacío si falla.
    """
    try:
        # Limpiar posibles restos de markdown
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        data = json.loads(clean)
        return data
    except json.JSONDecodeError as e:
        log.error("JSON inválido en respuesta Qwen3: %s — raw: %s", e, raw[:200])
        return {"concepts": [], "concept_relations": []}


def _make_concept_id(name: str) -> str:
    """Genera concept_id reproducible desde el nombre."""
    slug = re.sub(r"[^\w]", "_", name.lower().strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return f"concept_{slug[:60]}"


# ---------------------------------------------------------------------------
# Procesado de un artículo
# ---------------------------------------------------------------------------

def process_article(article: dict) -> bool:
    """
    Extrae conceptos de un artículo y los carga en FalkorDB.
    Retorna True si OK, False si error.
    """
    article_id = article["article_id"]
    title = article["title"]

    if _article_in_falkor(article_id):
        log.info("  SKIP '%s' — ya en FalkorDB", title[:50])
        return True

    # 1. Recuperar chunks y reconstruir texto
    chunks = get_chunks_for_article(article["id"])
    if not chunks:
        log.warning("  Sin chunks para '%s'", title[:50])
        return False

    text = _reconstruct_text(chunks)

    # 2. Llamar a Qwen3
    log.info("  Extrayendo conceptos: '%s'", title[:50])
    try:
        raw = extract_concepts(text, title=title, ontology_classes=ONTOLOGY_CLASSES)
    except Exception as e:
        log.error("  Ollama error para '%s': %s", title[:50], e)
        return False

    data = _parse_concepts_response(raw)
    concepts = data.get("concepts", [])
    concept_relations = data.get("concept_relations", [])

    if not concepts:
        log.warning("  Sin conceptos extraídos para '%s'", title[:50])

    # 3. Upsert Article en FalkorDB
    upsert_article(
        article_id=article_id,
        title=title,
        language=article["language"],
        issue_date=str(article["issue_date"]),
    )

    # 4. Upsert Authors y relaciones WRITTEN_BY
    pg_authors = article.get("authors", [])  # lista de dicts desde get_authors_for_article
    for a in pg_authors:
        author_id = f"author_{re.sub(r'[^w]', '_', a['name'].lower())}"
        upsert_author(author_id=author_id, name=a["name"])
        link_written_by(article_id=article_id, author_id=author_id)

    # 5. Upsert Concepts y relaciones Article→Concept
    concept_id_map = {}  # name → concept_id para concept_relations
    for c in concepts:
        name = c.get("name", "").strip()
        ontology_class = c.get("ontology_class", "ScientificConcept")
        relation = c.get("relation", "discusses")

        if not name:
            continue

        # Resolver alias antes de validar
        ontology_class = ALIAS_MAP.get(ontology_class, ontology_class)

        # Validar ontology_class
        if ontology_class not in ONTOLOGY_CLASSES:
            log.warning("  Clase desconocida '%s' para concepto '%s' — usando ScientificConcept",
                        ontology_class, name)
            ontology_class = "ScientificConcept"

        concept_id = _make_concept_id(name)
        concept_id_map[name] = concept_id

        upsert_concept(concept_id=concept_id, name=name, ontology_class=ontology_class)

        link_fn = RELATION_MAP.get(relation, link_discusses)
        link_fn(article_id=article_id, concept_id=concept_id)

    # 6. Concept→Concept relations
    for rel in concept_relations:
        source = rel.get("source", "").strip()
        target = rel.get("target", "").strip()
        rel_type = rel.get("type", "").strip()

        source_id = concept_id_map.get(source)
        target_id = concept_id_map.get(target)

        if not source_id or not target_id:
            log.debug("  Concepto no encontrado en mapa: '%s' → '%s'", source, target)
            continue

        if rel_type == "relates_to":
            link_relates_to(source_id, target_id)
        elif rel_type == "subtopic_of":
            link_subtopic_of(source_id, target_id)
        else:
            log.debug("  Relación desconocida '%s', ignorando", rel_type)

    log.info("  OK: %d conceptos, %d relaciones concepto→concepto",
             len(concepts), len(concept_relations))
    return True


# ---------------------------------------------------------------------------
# Orquestador
# ---------------------------------------------------------------------------

def run(year: int = None, article_id: str = None) -> None:
    if not health_check():
        log.error("Ollama no disponible o modelo %s no cargado", config.OLLAMA_MODEL_CLEAN)
        sys.exit(1)

    if article_id:
        article = get_article_by_article_id(article_id)
        if not article:
            log.error("Artículo no encontrado: %s", article_id)
            sys.exit(1)
        articles = [article]
    else:
        articles = list_articles(year=year)
        articles = [a for a in articles if a["processing_status"] == "completed"]

    log.info("Artículos a procesar: %d", len(articles))

    ok = fail = skip = 0
    for article in articles:
        # get_authors_for_article devuelve lista de dicts — adjuntamos al dict
        from src.db.postgres import get_authors_for_article
        article["authors"] = get_authors_for_article(article["id"])

        result = process_article(article)
        if result:
            ok += 1
        else:
            fail += 1

    stats = graph_stats()
    log.info("Completado: %d OK, %d fallos", ok, fail)
    log.info("FalkorDB stats: %s", stats)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--year", type=int, help="Procesar solo un año")
    cli.add_argument("--article-id", help="Procesar un artículo concreto")
    args = cli.parse_args()

    try:
        run(year=args.year, article_id=args.article_id)
    finally:
        close_pool()
        close_client()
