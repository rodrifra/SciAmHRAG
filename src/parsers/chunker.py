"""
chunker.py — Chunking híbrido PRE-EMBEDDING
=============================================
Fase 2 del pipeline: se ejecuta DESPUÉS de cleaner.py y ANTES de la vectorización.

Estrategia híbrida:
  - Unidad base: párrafo (respetando estructura del MD preservada por Marker/cleaner)
  - Si párrafo <= 300 tokens: chunk = párrafo completo
  - Si párrafo > 300 tokens: subdivisión con overlap de 100 tokens
  - Tokenizer: mE5-base, límite hard 512 tokens, óptimo 300

Modos de ejecución:
  --dry-run : vuelca JSON en disco (config.OUTPUT_DIR/YYYY/stem_chunks.json)
              útil para inspección y cargas aisladas sin tocar la BD
  (default) : escribe directamente en PostgreSQL + Qdrant

Qué escribe:
  PostgreSQL: tabla articles, authors, article_authors, sections, chunks
  Qdrant:     vectores de chunks (embedding_id = uuid compartido con PostgreSQL)

TODO v2:
  - Vectorizar también secciones completas en Qdrant para retrieval de grano grueso
    (añadir embedding_id a tabla sections en schema, insertar con type="section")
  - Actualmente sections se inserta en PostgreSQL pero NO en Qdrant

Input:  config.OUTPUT_DIR/YYYY/stem_clean.json  (output de cleaner.py)
Output: PostgreSQL + Qdrant  |  config.OUTPUT_DIR/YYYY/stem_chunks.json (--dry-run)
"""

import argparse
import json
import logging
import re
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ── Tokenizer mE5 ──────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore", message=".*incorrect regex pattern.*")
from transformers import AutoTokenizer
_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        log.info("Cargando tokenizer mE5...")
        _tokenizer = AutoTokenizer.from_pretrained(config.LABSE_MODEL_PATH)
    return _tokenizer

def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text, add_special_tokens=False))

def tokenize(text: str) -> list[int]:
    return get_tokenizer().encode(text, add_special_tokens=False)

def decode_tokens(token_ids: list[int]) -> str:
    return get_tokenizer().decode(token_ids, skip_special_tokens=True)

# ── Slugify ──────────────────────────────────────────────────────────────────
def _slugify(text: str) -> str:
    """Genera slug para article_id: sciam_YYYY_MM_slug"""
    import unicodedata
    text = unicodedata.normalize("NFD", text.lower())
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "_", text).strip("_")
    return text[:50]  # máximo 50 chars para el slug

def make_article_id(year: int, month: int, title: str) -> str:
    return f"sciam_{year}_{month:02d}_{_slugify(title)}"

# ── Chunking ─────────────────────────────────────────────────────────────────
MAX_TOKENS = config.CHUNK_SIZE
OVERLAP_TOKENS = config.CHUNK_OVERLAP

def _split_paragraph(text: str) -> list[str]:
    """
    Divide un párrafo > MAX_TOKENS en sub-chunks con overlap.
    Overlap solo se aplica en subdivisiones forzadas, no entre párrafos.
    """
    token_ids = tokenize(text)
    chunks = []
    start = 0
    while start < len(token_ids):
        end = min(start + MAX_TOKENS, len(token_ids))
        chunk_text = decode_tokens(token_ids[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(token_ids):
            break
        start = end - OVERLAP_TOKENS  # overlap hacia atrás
    return chunks

def chunk_article(clean_text: str) -> list[dict]:
    """
    Divide el texto limpio de un artículo en chunks.
    Devuelve lista de dicts con: text, token_count, chunk_index
    """
    # Dividir por párrafos (doble salto de línea)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_text) if p.strip()]

    raw_chunks = []
    buffer = ""
    buffer_tokens = 0

    for para in paragraphs:
        n_tokens = count_tokens(para)

        if n_tokens > MAX_TOKENS:
            # Flushear buffer acumulado antes de subdividir
            if buffer:
                raw_chunks.append(buffer)
                buffer = ""
                buffer_tokens = 0
            raw_chunks.extend(_split_paragraph(para))
        elif buffer_tokens + n_tokens < config.CHUNK_MIN_TOKENS:
            # Acumular: ni el buffer ni el párrafo solos llegan al mínimo
            buffer = (buffer + "\n\n" + para).strip() if buffer else para
            buffer_tokens += n_tokens
        else:
            if buffer:
                # Fusionar buffer con párrafo actual si juntos no superan MAX
                combined_tokens = buffer_tokens + n_tokens
                if combined_tokens <= MAX_TOKENS:
                    raw_chunks.append((buffer + "\n\n" + para).strip())
                else:
                    raw_chunks.append(buffer)
                    raw_chunks.append(para)
                buffer = ""
                buffer_tokens = 0
            else:
                raw_chunks.append(para)

    # Flushear buffer residual
    if buffer:
        if raw_chunks:
            # Fusionar con el último chunk si cabe
            last = raw_chunks[-1]
            if count_tokens(last) + buffer_tokens <= MAX_TOKENS:
                raw_chunks[-1] = (last + "\n\n" + buffer).strip()
            else:
                raw_chunks.append(buffer)
        else:
            raw_chunks.append(buffer)

    result = []
    for i, text in enumerate(raw_chunks):
        if not text.strip():
            continue
        result.append({
            "chunk_index": i + 1,
            "content": text,
            "token_count": count_tokens(text),
            "embedding_id": str(uuid.uuid4()),
        })
    return result

# ── Procesado de artículo ────────────────────────────────────────────────────
def process_article(article: dict, section_order_start: int = 1) -> dict:
    """
    Recibe un artículo del clean.json y devuelve estructura lista para BD/JSON.
    Incluye article_id, chunks, section y metadata de autores.
    """
    year = article.get("year")
    month = article.get("month")
    title = article.get("title", "untitled")
    article_id = make_article_id(year, month, title)

    clean_text = article.get("clean_text", "")
    chunks = chunk_article(clean_text)

    return {
        "article_id": article_id,
        "title": title,
        "journal": article.get("magazine", "Scientific American"),
        "language": article.get("language", "en"),
        "issue_date": date(year, month, 1).isoformat(),
        "page_start": article.get("page_start"),
        "pdf_path": article.get("source_pdf", ""),
        "word_count": len(clean_text.split()),
        "authors": article.get("authors", []),
        "section_title": article.get("section", None),
        "chunks": chunks,
    }

# ── Dry-run: volcar JSON ──────────────────────────────────────────────────────
def write_chunks_json(processed_articles: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(processed_articles, f, ensure_ascii=False, indent=2)
    log.info(f"Dry-run: chunks escritos en {out_path}")

# ── Revistas ya cargadas / reemplazo por revista ──────────────────────────────
_ISSUE_WHERE = "EXTRACT(year FROM issue_date) = %s AND pdf_path LIKE %s"


def _issue_keys(processed_articles: list[dict]) -> list[tuple[int, str]]:
    """(año, stem del PDF) de las revistas presentes en processed_articles."""
    from pathlib import Path

    issues = set()
    for art in processed_articles:
        if not art.get("pdf_path"):
            log.warning(f"  '{art['title']}' sin source_pdf: no se puede localizar la revista en la base")
            continue
        issues.add((int(art["issue_date"][:4]), Path(art["pdf_path"]).stem))
    return sorted(issues)


def _issue_count(cur, year: int, stem: str) -> int:
    """Artículos que ya hay en PostgreSQL de esa revista."""
    cur.execute(f"SELECT count(*) FROM articles WHERE {_ISSUE_WHERE}", (year, f"%/{stem}.pdf"))
    return cur.fetchone()[0]


def _replace_issues(cur, pg, qd, processed_articles: list[dict]) -> None:
    """
    Borra de PostgreSQL y Qdrant todos los artículos de las revistas (año + stem
    del PDF) que se van a cargar. Los chunks, secciones y article_authors se van
    con ON DELETE CASCADE; la tabla authors se conserva.
    Solo se llama con --replace.
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    for year, stem in _issue_keys(processed_articles):
        params = (year, f"%/{stem}.pdf")
        cur.execute(f"SELECT article_id FROM articles WHERE {_ISSUE_WHERE}", params)
        old_ids = [r[0] for r in cur.fetchall()]
        for aid in old_ids:
            qd.delete(
                collection_name=config.QDRANT_COLLECTION,
                points_selector=Filter(must=[FieldCondition(
                    key="article_id", match=MatchValue(value=aid),
                )]),
            )
        cur.execute(f"DELETE FROM articles WHERE {_ISSUE_WHERE}", params)
        pg.commit()
        log.info(f"  Revista {stem} ({year}): {len(old_ids)} artículos previos borrados")


def write_to_db(processed_articles: list[dict], replace: bool = False) -> None:
    """
    Escribe en PostgreSQL (articles, authors, article_authors, sections, chunks)
    y en Qdrant (vectores de chunks).
    Si la revista ya existe en la base: sin replace no se toca; con replace se
    borra entera y se carga de nuevo.
    Importación diferida para no requerir dependencias en dry-run.
    """
    # Importar aquí para no fallar en dry-run si no están instaladas
    try:
        import psycopg2
        from qdrant_client import QdrantClient
        from qdrant_client.models import PointStruct
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        log.error(f"Dependencia no disponible: {e}")
        sys.exit(1)

    # Conexión PostgreSQL
    pg = psycopg2.connect(
        host=config.POSTGRES_HOST,
        port=config.POSTGRES_PORT,
        dbname=config.POSTGRES_DB,
        user=config.POSTGRES_USER,
        password=config.POSTGRES_PASSWORD,
    )
    cur = pg.cursor()

    # Sin --replace, una revista que ya está en la base no se toca
    if not replace:
        existing = [(y, st, n) for y, st in _issue_keys(processed_articles)
                    if (n := _issue_count(cur, y, st))]
        if existing:
            for y, st, n in existing:
                log.warning(f"  Revista {st} ({y}): ya existe en la base ({n} artículos), no se carga. "
                            f"Usa --replace para borrarla y cargarla de nuevo")
            cur.close()
            pg.close()
            return

    # Conexión Qdrant
    qd = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)

    # Modelo mE5-base para embeddings
    log.info("Cargando modelo mE5-base para embeddings...")
    model = SentenceTransformer(config.LABSE_MODEL_PATH)

    # Con --replace se borra antes la revista entera (modelo ya cargado: si falla
    # la carga del modelo no se borra nada)
    if replace:
        _replace_issues(cur, pg, qd, processed_articles)

    for art in processed_articles:
        try:
            # 1. Insertar artículo
            cur.execute("""
                INSERT INTO articles
                    (article_id, title, journal, language, issue_date,
                     page_start, pdf_path, word_count, processing_status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'processing')
                ON CONFLICT (article_id) DO UPDATE SET processing_status = 'processing'
                RETURNING id
            """, (
                art["article_id"], art["title"], art["journal"],
                art["language"], art["issue_date"], art["page_start"],
                art["pdf_path"], art["word_count"],
            ))
            article_db_id = cur.fetchone()[0]

            # Limpiar chunks y sections previos para evitar duplicados en recargas
            cur.execute("DELETE FROM chunks WHERE article_id = %s", (article_db_id,))
            cur.execute("DELETE FROM sections WHERE article_id = %s", (article_db_id,))

            # Borrar puntos Qdrant del artículo (UUIDs cambian al regenerar chunks)
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            qd.delete(
                collection_name=config.QDRANT_COLLECTION,
                points_selector=Filter(
                    must=[FieldCondition(
                        key="article_id",
                        match=MatchValue(value=art["article_id"]),
                    )]
                ),
            )

            # 2. Insertar autores y relación article_authors
            for order, author_name in enumerate(art["authors"], start=1):
                cur.execute("""
                    INSERT INTO authors (name)
                    VALUES (%s)
                    ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
                    RETURNING id
                """, (author_name,))
                author_db_id = cur.fetchone()[0]
                cur.execute("""
                    INSERT INTO article_authors (article_id, author_id, author_order)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, (article_db_id, author_db_id, order))

            # 3. Insertar sección en PostgreSQL (NO en Qdrant — v2)
            # TODO v2: vectorizar secciones completas en Qdrant para retrieval
            # de grano grueso. Añadir embedding_id a tabla sections y usar
            # type="section" en Qdrant para distinguir de chunks.
            section_db_id = None
            if art.get("section_title") or art.get("chunks"):
                section_content = "\n\n".join(
                    c["content"] for c in art["chunks"]
                )
                cur.execute("""
                    INSERT INTO sections
                        (article_id, section_order, title, content, token_count)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                """, (
                    article_db_id, 1, art.get("section_title"),
                    section_content,
                    sum(c["token_count"] for c in art["chunks"]),
                ))
                section_db_id = cur.fetchone()[0]

            # 4. Insertar chunks en PostgreSQL + Qdrant
            chunk_texts = [c["content"] for c in art["chunks"]]
            log.info(f"  Generando {len(chunk_texts)} embeddings para '{art['title']}'...")
            embeddings = model.encode(chunk_texts, show_progress_bar=False)

            qdrant_points = []
            for chunk, embedding in zip(art["chunks"], embeddings):
                # PostgreSQL
                cur.execute("""
                    INSERT INTO chunks
                        (article_id, section_id, chunk_order, content,
                         token_count, embedding_id)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, (
                    article_db_id, section_db_id,
                    chunk["chunk_index"], chunk["content"],
                    chunk["token_count"], chunk["embedding_id"],
                ))
                # Preparar punto Qdrant
                qdrant_points.append(PointStruct(
                    id=chunk["embedding_id"],
                    vector=embedding.tolist(),
                    payload={
                        "article_id": art["article_id"],
                        "title": art["title"],
                        "section": art.get("section_title"),
                        "language": art["language"],
                        "year": art["issue_date"][:4],
                        "month": art["issue_date"][5:7],
                        "chunk_index": chunk["chunk_index"],
                        "type": "chunk",  # v2: añadir "section" para secciones
                    }
                ))

            # Insertar batch en Qdrant
            qd.upsert(
                collection_name=config.QDRANT_COLLECTION,
                points=qdrant_points,
            )

            # Marcar artículo como completado
            cur.execute("""
                UPDATE articles SET processing_status = 'completed'
                WHERE id = %s
            """, (article_db_id,))

            pg.commit()
            log.info(f"  OK: '{art['title']}' — {len(art['chunks'])} chunks")

        except Exception as e:
            pg.rollback()
            log.error(f"  ERROR '{art['title']}': {e}")
            cur.execute("""
                UPDATE articles SET processing_status = 'failed',
                processing_error = %s WHERE article_id = %s
            """, (str(e), art["article_id"]))
            pg.commit()

    cur.close()
    pg.close()

# ── Load JSON: cargar chunks.json en BD ──────────────────────────────────────
def load_chunks_from_json(chunks_json: Path, replace: bool = False) -> None:
    """
    Carga un _chunks.json ya generado directamente en PostgreSQL + Qdrant,
    saltándose el chunking. Útil para recargas sin reprocesar PDFs.
    """
    log.info(f"Cargando desde JSON: {chunks_json}")
    try:
        with open(chunks_json, "r", encoding="utf-8") as f:
            processed = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        log.error(f"Error leyendo {chunks_json}: {e}")
        return
    write_to_db(processed, replace=replace)


def load_corpus_from_json(years: list[int] | None = None, replace: bool = False) -> None:
    output_dir = Path(config.OUTPUT_DIR)
    target_years = years or config.YEARS

    for year in target_years:
        year_dir = output_dir / str(year)
        if not year_dir.exists():
            log.warning(f"Año {year} no encontrado")
            continue
        for chunks_json in sorted(year_dir.glob("*_chunks.json")):
            load_chunks_from_json(chunks_json, replace=replace)



def chunk_issue(clean_json: Path, dry_run: bool = False, replace: bool = False) -> None:
    log.info(f"Procesando: {clean_json}")
    try:
        with open(clean_json, "r", encoding="utf-8") as f:
            articles = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        log.error(f"Error leyendo {clean_json}: {e}")
        return

    processed = []
    for i, article in enumerate(articles):
        title = article.get("title", f"artículo {i+1}")
        year = article.get("year")
        month = article.get("month")
        if not year or not month or year < 1800 or month < 1 or month > 12:
            log.warning(f"  [{i+1}/{len(articles)}] SKIP '{title}' — metadatos inválidos (year={year}, month={month})")
            continue
        log.info(f"  [{i+1}/{len(articles)}] {title}")
        processed.append(process_article(article))
        n_chunks = len(processed[-1]["chunks"])
        log.info(f"    → {n_chunks} chunks")

    if dry_run:
        out_path = clean_json.parent / clean_json.name.replace("_clean.json", "_chunks.json")
        write_chunks_json(processed, out_path)
    else:
        write_to_db(processed, replace=replace)


def chunk_corpus(years: list[int] | None = None, dry_run: bool = False, replace: bool = False) -> None:
    output_dir = Path(config.OUTPUT_DIR)
    target_years = years or config.YEARS

    for year in target_years:
        year_dir = output_dir / str(year)
        if not year_dir.exists():
            log.warning(f"Año {year} no encontrado")
            continue
        for clean_json in sorted(year_dir.glob("*_clean.json")):
            if "_chunks_" in clean_json.name:
                continue
            chunk_issue(clean_json, dry_run=dry_run, replace=replace)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--year", type=int, nargs="+", help="Años a procesar (default: config.YEARS)")
    cli.add_argument("--stem", type=str, help="Procesar solo un fichero (e.g. 0101)")
    cli.add_argument("--dry-run", action="store_true",
                     help="Volcar JSON en disco en lugar de escribir en BD")
    cli.add_argument("--load-json", action="store_true",
                     help="Cargar _chunks.json existentes en BD (sin reprocesar PDFs)")
    cli.add_argument("--replace", action="store_true",
                     help="Si la revista ya existe en la base, borrarla entera y cargarla de nuevo "
                          "(sin este flag no se toca)")
    args = cli.parse_args()

    if args.load_json:
        if args.stem and args.year:
            year = args.year[0]
            chunks_json = Path(config.OUTPUT_DIR) / str(year) / f"{args.stem}_chunks.json"
            load_chunks_from_json(chunks_json, replace=args.replace)
        else:
            load_corpus_from_json(years=args.year, replace=args.replace)
    elif args.stem and args.year:
        year = args.year[0]
        clean_json = Path(config.OUTPUT_DIR) / str(year) / f"{args.stem}_clean.json"
        chunk_issue(clean_json, dry_run=args.dry_run, replace=args.replace)
    else:
        chunk_corpus(years=args.year, dry_run=args.dry_run, replace=args.replace)
