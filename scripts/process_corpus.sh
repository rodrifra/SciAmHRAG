#!/bin/bash
# process_corpus.sh — Pipeline completo corpus SciAm EN
# Flujo por PDF:
#   1. marker_single:       PDF → <MARKER_OUTPUT_BASE>/YYYY/stem/  (data/temp por defecto)
#   2. pdf_parser.py:       MD  → data/processed/YYYY/stem.json
#   3. cleaner.py:          stem.json → stem_clean.json
#   4. chunker.py:          stem_clean.json → PostgreSQL + Qdrant
#   5. concept_extractor.py --year --stem → FalkorDB conceptos
#   6. [por año, al final]  enrich_new_classes.py --year → FalkorDB enriquecimiento
#   7. [por año, al final]  relation_extractor.py --year → FalkorDB relaciones
#
# PDF originales NO se tocan (necesarios para Gemma vision en v2)
# El Markdown de Marker se CONSERVA tras parsear (permite repetir el parseo sin
# volver a pasar por Marker). CLEAN_MARKER=1 lo borra para ahorrar disco.
# Idempotencia:
#   - parser:   skippea si existe stem.json
#   - cleaner:  skippea si existe stem_clean.json (check en este script)
#   - chunker:  salta la revista si ya está en la base; con REPARSE=1 la borra y la carga de nuevo (--replace)
#   - concept_extractor: idempotente (upsert FalkorDB)
#   - enrich:   idempotente (upsert FalkorDB)
#   - relation_extractor: idempotente (skippea pares ya procesados)
#
# Requisitos: entorno virtual activo (o VENV=/ruta/al/venv), .env configurado
# (ver .env.example) y marker_single instalado (solo hace falta para PDFs nuevos).
#
# Uso:
#   bash scripts/process_corpus.sh               # procesa 2010-2013
#   bash scripts/process_corpus.sh 2011          # procesa solo 2011
#   bash scripts/process_corpus.sh 2011 2012     # procesa 2011 y 2012
#   CLEAN_MARKER=1 bash scripts/process_corpus.sh 2011   # borra el output de Marker tras parsear
#   REPARSE=1 bash scripts/process_corpus.sh 2011        # repite parser y cleaner con el Markdown existente
#                                                        # y reemplaza la revista en la base

set -euo pipefail

# ── Entorno ──────────────────────────────────────────────────────────────────
# La raíz del proyecto se deduce de la ubicación de este script, así que puede
# lanzarse desde cualquier directorio.
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"    # este script vive en scripts/
cd "$PROJECT"

# Activa un entorno virtual solo si se indica (VENV=/ruta/al/venv). Si no, usa el activo.
if [ -n "${VENV:-}" ]; then
    source "$VENV/bin/activate"
fi

# ── Configuración ────────────────────────────────────────────────────────────
# Las rutas salen de config.py (que lee .env): una única fuente de verdad.
cfg() { python3 -c "import config; print(config.$1)"; }
PDF_BASE="$(cfg PDF_DIR_EN)"         # estructura: <PDF_DIR_EN>/<siglo>/<año>/<stem>.pdf
PROCESSED="$(cfg OUTPUT_DIR)"
LOGS_DIR="$(cfg LOGS_DIR)"
MARKER_OUTPUT="$(cfg MARKER_OUTPUT_BASE)"   # el parser lee de aquí
LOG_FILE="$LOGS_DIR/process_corpus_$(date +%Y%m%d_%H%M%S).log"

YEAR_START=${1:-2010}
YEAR_END=${2:-$YEAR_START}
if [ $# -eq 0 ]; then
    YEAR_START=2010
    YEAR_END=2013
fi

# ── Setup ────────────────────────────────────────────────────────────────────
mkdir -p "$LOGS_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "Iniciando pipeline completo SciAm EN $YEAR_START-$YEAR_END"
log "Log: $LOG_FILE"

total=0; ok=0; fail=0

# ── Bucle principal ──────────────────────────────────────────────────────────
for year in $(seq "$YEAR_START" "$YEAR_END"); do
    mkdir -p "$MARKER_OUTPUT/$year"

    century="${year:0:2}00"    # mismo cálculo que pdf_parser.py
    pdf_dir="$PDF_BASE/$century/$year"
    if [ ! -d "$pdf_dir" ]; then
        log "WARN: No existe $pdf_dir, saltando"
        continue
    fi

    log "══ Año $year ══"
    year_ok=0; year_fail=0

    for pdf_path in "$pdf_dir"/*.pdf; do
        [ -f "$pdf_path" ] || continue

        stem=$(basename "$pdf_path" .pdf)
        marker_dir="$MARKER_OUTPUT/$year/$stem"
        out_json="$PROCESSED/$year/${stem}.json"
        out_clean="$PROCESSED/$year/${stem}_clean.json"
        total=$((total + 1))

        # REPARSE=1: repite parser y cleaner borrando sus JSON (el Markdown de Marker
        # se reutiliza) y pasa --replace al chunker para que reemplace la revista.
        chunker_flag=""
        if [ "${REPARSE:-0}" = "1" ]; then
            rm -f "$out_json" "$out_clean"
            chunker_flag="--replace"
            log "  [$stem] REPARSE=1: JSON borrados, se repiten parser y cleaner y se reemplaza la revista"
        fi

        log "  [$stem] ── inicio ──"

        # ── 1. Marker ────────────────────────────────────────────────────────
        if [ -f "$out_json" ]; then
            log "  [$stem] parser: ya existe, saltando marker+parser"
        else
            if [ -d "$marker_dir" ]; then
                log "  [$stem] marker: output ya existe, saltando"
            else
                log "  [$stem] marker: procesando..."
                if ! marker_single "$pdf_path" --output_dir "$MARKER_OUTPUT/$year" >> "$LOG_FILE" 2>&1; then
                    log "  [$stem] ERROR en marker"
                    fail=$((fail + 1)); year_fail=$((year_fail + 1))
                    continue
                fi
            fi

            if [ ! -d "$marker_dir" ]; then
                log "  [$stem] ERROR: marker no generó output en $marker_dir"
                fail=$((fail + 1)); year_fail=$((year_fail + 1))
                continue
            fi

            # ── 2. Parser ────────────────────────────────────────────────────
            log "  [$stem] parser: procesando..."
            if ! python3 src/parsers/pdf_parser.py --year "$year" --stem "$stem" >> "$LOG_FILE" 2>&1; then
                log "  [$stem] ERROR en parser (marker conservado en $marker_dir)"
                fail=$((fail + 1)); year_fail=$((year_fail + 1))
                continue
            fi
            if [ "${CLEAN_MARKER:-0}" = "1" ]; then
                rm -rf "$marker_dir"
                log "  [$stem] parser: OK — output de marker eliminado (CLEAN_MARKER=1)"
            else
                log "  [$stem] parser: OK — output de marker conservado"
            fi
        fi

        # ── 3. Cleaner ───────────────────────────────────────────────────────
        if [ -f "$out_clean" ]; then
            log "  [$stem] cleaner: ya existe, saltando"
        else
            log "  [$stem] cleaner: procesando..."
            if ! python3 src/parsers/cleaner.py --year "$year" --stem "$stem" >> "$LOG_FILE" 2>&1; then
                log "  [$stem] ERROR en cleaner"
                fail=$((fail + 1)); year_fail=$((year_fail + 1))
                continue
            fi
            log "  [$stem] cleaner: OK"
        fi

        # ── 4. Chunker ───────────────────────────────────────────────────────
        log "  [$stem] chunker: procesando..."
        if ! python3 src/parsers/chunker.py --year "$year" --stem "$stem" $chunker_flag >> "$LOG_FILE" 2>&1; then
            log "  [$stem] ERROR en chunker"
            fail=$((fail + 1)); year_fail=$((year_fail + 1))
            continue
        fi
        log "  [$stem] chunker: OK"

        log "  [$stem] ── OK ──"
        ok=$((ok + 1)); year_ok=$((year_ok + 1))
    done

    # ── 5. Concept extractor (una vez por año) ───────────────────────────────
    if [ "$year_ok" -gt 0 ]; then
        log "  [año $year] concept_extractor: procesando..."
        if ! python3 src/pipeline/concept_extractor.py --year "$year" >> "$LOG_FILE" 2>&1; then
            log "  [año $year] WARN: concept_extractor falló (no crítico)"
        else
            log "  [año $year] concept_extractor: OK"
        fi
    fi

    # ── 6. Enrich (una vez por año) ───────────────────────────────────────────
    if [ "$year_ok" -gt 0 ]; then
        log "  [año $year] enrich_new_classes: procesando..."
        if ! python3 src/db/enrich_new_classes.py --year "$year" >> "$LOG_FILE" 2>&1; then
            log "  [año $year] WARN: enrich_new_classes falló (no crítico)"
        else
            log "  [año $year] enrich_new_classes: OK"
        fi

        # ── 7. Relation extractor (una vez por año) ───────────────────────────
        log "  [año $year] relation_extractor: procesando..."
        if ! python3 src/pipeline/relation_extractor.py --year "$year" >> "$LOG_FILE" 2>&1; then
            log "  [año $year] WARN: relation_extractor falló (no crítico)"
        else
            log "  [año $year] relation_extractor: OK"
        fi
    else
        log "  [año $year] Sin stems nuevos — saltando enrich y relation_extractor"
    fi

    log "  [año $year] resultado: $year_ok OK, $year_fail fallos"
done

# ── Resumen ──────────────────────────────────────────────────────────────────
log ""
log "════════════════════════════════"
log "Completado: $ok/$total OK, $fail fallos"
log "Log completo: $LOG_FILE"
