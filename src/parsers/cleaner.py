"""
cleaner.py — Limpieza de texto PRE-CHUNKING
============================================
Fase 2 del pipeline: se ejecuta DESPUÉS de pdf_parser.py y ANTES de chunker.py.

Qué elimina (MVP):
  - Bloques duplicados (pies de foto repetidos en cuerpo + caption)
  - Sección "More To Explore" y referencias bibliográficas finales
  - Pies de foto / captions de imágenes

Qué se pospone:
  - Pies de foto → v2/v3: Gemma3 vision leerá imágenes y los describirá,
    integrando la información visual con el artículo
  - Referencias "More To Explore" → v2: relaciones `supports` en FalkorDB
    (artículos que se citan entre sí)

NOTA: Pueden existir otras limpiezas en fases posteriores del pipeline
(p.ej. normalización para FTS en PostgreSQL, preprocesado para Qwen3 Q&A).
Esta es específicamente la limpieza semántica previa a la vectorización.

Modelo: Qwen3 30B Q4_K_M vía Ollama (100% GPU, RTX 5090)
Input:  config.OUTPUT_DIR/YYYY/stem.json  (output de pdf_parser.py)
Output: config.OUTPUT_DIR/YYYY/stem_clean.json
"""

import json
import logging
import requests
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

OLLAMA_URL = f"{config.OLLAMA_HOST}/api/generate"
MODEL = config.OLLAMA_MODEL_CLEAN  # ajusta al nombre exacto en tu ollama list

CLEAN_PROMPT = """\
rol: scientific text cleaner and SciAm magazine expert
Article title: {title}
Author(s): {authors}

Below is the raw extracted text of a Scientific American article.
It may contain interleaved advertisements, duplicate paragraphs, image captions,
photo descriptions, "More To Explore" sections, or bibliographic references.

Your task:
1. Return ONLY the clean article text.
2. Remove: any biographical paragraph about {authors} (credentials, publications,
    affiliations), duplicate blocks, image/photo captions, photo descriptions,
    figure captions (e.g. "density matters: ...", "Fig. 1: ..."), "More To Explore"
    sections, bibliographic references, subscription notices, page headers and
    footers, advertisement text. Remove the article title if it appears as a standalone first paragraph.
3. Do NOT summarize, paraphrase, or alter the article text in any way.
4. Preserve paragraph structure with blank lines between paragraphs.
5. If you are unsure whether something is part of the article, keep it.
6. Return only the cleaned text, no explanations or metadata.

TEXT:
{text}
"""


def _call_qwen(text: str, title: str = "", authors: str = "") -> str | None:
    """Llama a Qwen3 vía Ollama y devuelve el texto limpio."""
    authors_val = authors or "unknown"
    prompt = (CLEAN_PROMPT
              .replace("{title}", title)
              .replace("{authors}", authors_val)
              .replace("{text}", text))
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": 24576,
            "temperature": 0.0,  # determinista para limpieza
        }
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=600)
        r.raise_for_status()
        raw = r.json()
        return raw.get("response", "").strip()
    except requests.RequestException as e:
        log.error(f"Ollama error: {e}")
        return None

import re

def _remove_author_bio(text: str) -> str:
    """Elimina bloques [The Author]/[The Authors] y todo lo que sigue."""
    return re.sub(r'\[The Authors?\].*$', '', text, flags=re.DOTALL | re.IGNORECASE).strip()

def clean_article(article: dict) -> dict:
    """Limpia el campo 'content' de un artículo. Devuelve artículo con content limpio."""
    original = article.get("raw_text", "")
    if not original.strip():
        log.warning(f"Artículo sin content: {article.get('title', 'unknown')}")
        return article

    title = article.get("title", "")
    authors_str = ", ".join(article.get("authors", []))
    cleaned = _call_qwen(original, title=title, authors=authors_str)
    if cleaned is None:
        log.error(f"Fallo limpieza: {article.get('title', 'unknown')} — se conserva original")
        cleaned = original  # fallback: conservar original antes que perder datos

    cleaned = _remove_author_bio(cleaned)
    result = article.copy()
    result["clean_text"] = cleaned
    result["raw_text"] = original  # preservamos el raw por si acaso
    return result


def clean_issue(json_path: Path) -> Path | None:
    """
    Procesa un fichero stem.json completo.
    Devuelve el path del stem_clean.json generado, o None si falla.
    """
    log.info(f"Procesando: {json_path}")
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            issue = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        log.error(f"Error leyendo {json_path}: {e}")
        return None

    articles = issue if isinstance(issue, list) else issue.get("articles", [])
    if not articles:
        log.warning(f"Sin artículos en {json_path}")
        return None

    cleaned_articles = []
    for i, article in enumerate(articles):
        title = article.get("title", f"artículo {i+1}")
        log.info(f"  [{i+1}/{len(articles)}] {title}")
        t0 = time.time()
        cleaned_articles.append(clean_article(article))
        log.info(f"    → {time.time() - t0:.1f}s")
        print(f"\n{'='*60}")
        print(f"TÍTULO: {title}")
        print(f"--- CLEAN_TEXT (últimos 500 chars) ---")
        print(cleaned_articles[-1].get("clean_text", "")[-500:])
        print(f"{'='*60}\n")

    output = cleaned_articles

    out_path = json_path.parent / (json_path.stem + "_clean.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    log.info(f"Guardado: {out_path}")
    return out_path


def clean_corpus(years: list[int] | None = None) -> None:
    """
    Procesa todos los stem.json del OUTPUT_DIR para los años indicados.
    Si years=None, procesa todos los años disponibles.
    """
    output_dir = Path(config.OUTPUT_DIR)
    if not output_dir.exists():
        log.error(f"OUTPUT_DIR no existe: {output_dir}")
        return

    target_years = years or config.YEARS  # YEARS definido en config.py

    total, ok, fail = 0, 0, 0
    for year in target_years:
        year_dir = output_dir / str(year)
        if not year_dir.exists():
            log.warning(f"Año {year} no encontrado en {output_dir}")
            continue

        # Solo ficheros stem.json, excluir los _clean.json ya generados
        json_files = [
            p for p in year_dir.glob("*.json")
            if not p.stem.endswith("_clean")
            and not p.stem.endswith("_chunks")
        ]

        for json_path in sorted(json_files):
            total += 1
            result = clean_issue(json_path)
            if result:
                ok += 1
            else:
                fail += 1

    log.info(f"Completado: {ok}/{total} OK, {fail} fallos")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, help="Año a procesar (e.g. 2013)")
    ap.add_argument("--stem", help="Revista concreta (e.g. 0501)")
    args = ap.parse_args()

    if args.year and args.stem:
        json_path = Path(config.OUTPUT_DIR) / str(args.year) / f"{args.stem}.json"
        if not json_path.exists():
            log.error(f"No encontrado: {json_path}")
        else:
            clean_issue(json_path)
    elif args.year:
        clean_corpus(years=[args.year])
    else:
        clean_corpus(years=[2010, 2011, 2012, 2013])
