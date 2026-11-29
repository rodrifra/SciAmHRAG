#!/usr/bin/env python3
"""
enrich_new_classes.py
Enriquece artículos ya procesados con las clases nuevas de la ontología v2.

En lugar de re-extraer conceptos libremente (no determinista, puede generar
duplicados semánticos), hace un prompt dirigido: pregunta a Qwen3 si alguna
de las clases nuevas aparece en el texto del artículo.

Solo añade — no borra ni modifica conceptos existentes.
Idempotente: si el concepto ya existe en FalkorDB para ese artículo, el upsert
no crea duplicado.

Uso:
  cd <repository root>
  source .venv/bin/activate
  python3 src/db/enrich_new_classes.py                  # todos los artículos
  python3 src/db/enrich_new_classes.py --year 2010      # solo un año
  python3 src/db/enrich_new_classes.py --dry-run        # sin escribir en FalkorDB
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

# Fix shadowing: src/db/falkordb.py tiene el mismo nombre que la librería.
# Eliminar src/db/ del path antes de cualquier import del proyecto.
_project_root = str(Path(__file__).resolve().parents[2])
sys.path = [p for p in sys.path if not p.endswith("src/db")]
sys.path.insert(0, _project_root)
import config
from ontology_config import ONTOLOGY_CLASSES, ALIAS_MAP
from src.db.postgres import get_chunks_for_article, list_articles, close_pool
from src.db.falkordb import (
    get_graph, upsert_concept, link_about, link_discusses, link_primary_area,
    close_client,
)
from src.llm.ollama import health_check
from src.pipeline.concept_extractor import _reconstruct_text, _make_concept_id, RELATION_MAP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# SOLO las clases nuevas introducidas en la ontología v2.
# No incluir clases que ya existían — Qwen3 no necesita buscarlas.
NEW_CLASSES_V2 = [
    # Clases existentes ausentes de NEW_CLASSES_V2 (bug: el script las rechazaba)
    "Physics", "Chemistry", "Mathematics", "NaturalScience",
    "Medicine", "Neuroscience", "EcologyZoology", "LifeHealthScience",
    "Geology", "Climatology", "Oceanography", "EarthEnvironmentalScience",
    "ComputerScience", "DataScience", "Engineering", "TechnologyScience",
    "Psychology", "AnthropologyArchaeology", "ScienceSociology", "SocialHumanScience",
    # Physics — nuevas y movidas
    "AstrophysicsCosmology", "TheoreticalPhysics", "QuantumMechanics", "ParticlePhysics",
    "NuclearPhysics", "CondensedMatterPhysics", "FluidDynamics", "AtmosphericPhysics",
    "Photonics", "SpacePhysics", "PlasmaPhysics",
    # Chemistry — nuevas
    "PhysicalChemistry", "AnalyticalChemistry", "Biochemistry", "Astrochemistry",
    # Mathematics — nuevas
    "Statistics", "GameTheory",
    # Biology — renombrada + subclases nuevas
    "Biology", "Genetics", "Genomics", "CellBiology", "MolecularBiology",
    "Microbiology", "Entomology", "PlantPathology", "AquacultureScience",
    "Physiology", "Anatomy", "ExperimentalBiology",
    # Biology — nuevas clases detectadas en corpus
    "EvolutionaryBiology", "Ecology",
    # Medicine — nuevas
    "MedicalImaging", "ClinicalResearch", "Epidemiology", "Pharmacology",
    "Immunology", "Virology", "Ophthalmology",
    # LifeHealthScience — nuevas
    "PublicHealth", "Agriculture",
    # EarthEnvironmentalScience — nuevas
    "AtmosphericScience", "Meteorology", "WaterResourceScience", "Geography",
    "EnvironmentalPolicy", "EnvironmentalEngineering", "EnvironmentalHealthScience",
    # Geology — nuevas
    "Geophysics", "Volcanology", "Geomorphology", "Geochronology",
    "Paleontology", "Glaciology",
    # Geology — nueva detectada en corpus
    "Seismology",
    # PlanetaryScience — nuevas
    "PlanetaryScience", "Planetology",
    # TechnologyScience — nuevas
    "ArtificialIntelligence", "Robotics", "MaterialsScience", "InformationScience",
    "SanitationTechnology", "TransportationScience",
    # TechnologyScience — nuevas detectadas en corpus
    "Nanotechnology", "Biotechnology",
    # Engineering — nuevas
    "AerospaceEngineering", "NuclearEngineering", "Bioengineering", "BiomedicalEngineering",
    # EnergyScience — nuevas
    "EnergyScience", "EnergyEfficiency",
    # SocialHumanScience — nuevas
    "EducationAndTraining", "Criminology", "Architecture", "SocialChoiceTheory",
    "PoliticalPhilosophy", "PoliticalScience", "CitizenScience", "Economics",
    "BusinessScience",
    # Psychology — nuevas
    "CognitiveScience",
    # AnthropologyArchaeology — nuevas
    "Paleoanthropology",
    # HistoryOfScience — nuevas
    "HistoryOfScience", "History",
    # Ontología v3 — nuevas clases propias
    "StringTheory", "Electromagnetism", "MarineBiology",
]

ENRICH_PROMPT_TEMPLATE = """You are a scientific concept classifier. Given the text of a scientific article, identify which of the following scientific classes are present in the text.

CRITICAL RULES:
- You MUST use ONLY the exact class names from the list below. No variations, no synonyms, no new classes.
- If a concept is not in the list, ignore it completely. Do not approximate.
- For each match, specify the relation: "about" (central topic), "has_primary_area" (primary field), or "discusses" (mentioned/related).
- Return ONLY a JSON array. No explanation, no markdown, no code blocks.

ALLOWED CLASSES (use these exact strings, nothing else):
{classes}

Article title: {title}

Article text:
{text}

Return format:
[
  {{"ontology_class": "ClassName", "relation": "discusses"}},
  ...
]
If no class matches, return: []
"""

def _call_ollama_enrich(text: str, title: str) -> str:
    """Llama a Ollama con el prompt de enriquecimiento dirigido."""
    import requests
    prompt = ENRICH_PROMPT_TEMPLATE.format(
        classes=", ".join(NEW_CLASSES_V2),
        title=title,
        text=text[:4000],  # limitamos más que en extracción normal — prompt es más largo
    )
    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/generate",
        json={
            "model": config.OLLAMA_MODEL_CLEAN,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 8192},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json().get("response", "")


def _parse_enrich_response(raw: str) -> list[dict]:
    try:
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        data = json.loads(clean)
        if isinstance(data, list):
            return data
        return []
    except json.JSONDecodeError as e:
        log.error("JSON inválido en respuesta enriquecimiento: %s — raw: %s", e, raw[:200])
        return []


def enrich_article(article: dict, dry_run: bool) -> tuple[int, int]:
    """
    Enriquece un artículo con clases nuevas.
    Retorna (conceptos_añadidos, conceptos_skipped_ya_existentes).
    """
    article_id = article["article_id"]
    title = article["title"]

    chunks = get_chunks_for_article(article["id"])
    if not chunks:
        log.warning("  Sin chunks: '%s'", title[:50])
        return 0, 0

    text = _reconstruct_text(chunks, max_tokens=4000)

    log.info("  Enriqueciendo: '%s'", title[:50])
    raw = _call_ollama_enrich(text, title=title)
    matches = _parse_enrich_response(raw)

    if not matches:
        log.info("  Sin clases nuevas detectadas")
        return 0, 0

    added = 0
    for m in matches:
        ontology_class = m.get("ontology_class", "").strip()
        relation = m.get("relation", "discusses").strip()

        ontology_class = ALIAS_MAP.get(ontology_class, ontology_class)

        if ontology_class not in ONTOLOGY_CLASSES:
            log.warning("  Clase fuera de lista: '%s' — ignorando", ontology_class)
            continue

        concept_id = _make_concept_id(ontology_class)

        if dry_run:
            log.info("  [DRY RUN] Añadiría: %s (%s) → %s", ontology_class, relation, article_id)
        else:
            upsert_concept(concept_id=concept_id, name=ontology_class, ontology_class=ontology_class)
            link_fn = RELATION_MAP.get(relation, link_discusses)
            link_fn(article_id=article_id, concept_id=concept_id)
            log.info("  + %s (%s)", ontology_class, relation)

        added += 1

    return added, 0


def run(year: int = None, dry_run: bool = False):
    if not health_check():
        log.error("Ollama no disponible")
        sys.exit(1)

    articles = list_articles(year=year)
    articles = [a for a in articles if a["processing_status"] == "completed"]
    log.info("Artículos a enriquecer: %d%s", len(articles), " [DRY RUN]" if dry_run else "")

    total_added = 0
    for article in articles:
        added, _ = enrich_article(article, dry_run=dry_run)
        total_added += added

    log.info("Completado. Conceptos nuevos añadidos: %d", total_added)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--year", type=int)
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()

    try:
        run(year=args.year, dry_run=args.dry_run)
    finally:
        close_pool()
        close_client()
