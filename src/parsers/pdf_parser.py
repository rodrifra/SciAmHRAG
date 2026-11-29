"""
pdf_parser.py — Parser de revistas Scientific American
Flujo: Marker (PDF→MD) → extracción directa por regex
Extrae artículos de FEATURES únicamente (DEPARTMENTS: v2).

Fuente de verdad: índice del MD generado por Marker.
  - Título, autores, sección, página y span: del índice del MD (2011+)
  - Sin span en índice (2010): JSON de Marker + scoring por offset
  - Texto: bloque MD entre spans, limpiado con regex
  - Sin LLM en el pipeline de parsing
"""

import re
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
log = logging.getLogger(__name__)


# ── Estructuras de datos ───────────────────────────────────────────────────────

@dataclass
class ArticleIndex:
    title: str
    section: str
    page_number: int
    authors: list[str] = field(default_factory=list)
    span_id: str = ""


@dataclass
class Article:
    title: str
    authors: list[str]
    section: str
    language: str = "en"
    magazine: str = "Scientific American"
    year: int = 0
    month: int = 0
    volume: int = 0
    issue_number: int = 0
    page_start: int = 0
    raw_text: str = ""
    source_pdf: str = ""


# Índice de FEATURES a partir de ago-2016: "**28 Título**" en negrita, sin enlace
# de página y con "*By Autor*" justo debajo (p. ej. 201608 y 201609).
_BOLD_ENTRY = re.compile(r'^\*\*(\d{2,3}) ([A-Z][^*\n]+?)\*\*')
# Departamentos fijos (y de épocas anteriores) que también salen en negrita con
# número de página y autor, pero no son reportajes. Lista a mantener.
_DEPT_TITLES = re.compile(
    r'^(forum|advances|the science of health|technofiles|recommended|skeptic|'
    r'anti gravity|graphic science|letters|science agenda|from the editor|'
    r'50, 100|technicalities|reviews|insights|innovations|staking claims|'
    r'ask the experts|working knowledge|voyages)\b', re.I)


# ── Parser principal ───────────────────────────────────────────────────────────

class SciAmParser:

    MONTHS = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12
    }

    MAX_BLOCK_CHARS = 120000  # sin LLM el límite es memoria, no contexto

    def parse(self, pdf_path: str | Path, marker_output_dir: str | Path) -> list[Article]:
        pdf_path = Path(pdf_path)
        marker_output_dir = Path(marker_output_dir)
        stem = pdf_path.stem

        md_path   = marker_output_dir / f"{stem}.md"
        meta_path = marker_output_dir / f"{stem}_meta.json"

        if not md_path.exists() or not meta_path.exists():
            log.error(f"Faltan archivos Marker en {marker_output_dir}")
            return []

        log.info(f"Procesando: {pdf_path.name}")

        md_text = md_path.read_text(encoding="utf-8")

        year, month, volume, issue_number = self._extract_metadata(md_text, pdf_path)
        log.info(f"  Revista: Scientific American {month}/{year} vol={volume} n={issue_number}")

        # Extraer artículos del índice MD (fuente única — JSON de Marker ignorado)
        index_entries, index_end = self._parse_index_from_md(md_text)

        log.info(f"  Artículos FEATURES: {len(index_entries)}")
        if not index_entries:
            return []

        span_map = self._build_span_map(md_text)
        for e in index_entries:
            log.info(f"  entry: p{e.page_number} span='{e.span_id}' '{e.title[:40]}'")
        blocks = self._split_md_by_articles(md_text, span_map, index_entries, index_end)

        articles = []
        for entry, block in blocks:
            log.info(f"  bloque '{entry.title[:30]}': {len(block)} chars")
            text = self._clean_block(block)
            if not text:
                log.warning(f"  Bloque vacío para '{entry.title[:40]}'")
                continue

            authors = entry.authors or self._extract_authors(block[:1000])
            article = Article(
                title=entry.title,
                authors=authors,
                section=entry.section,
                language="en",
                magazine="Scientific American",
                year=year,
                month=month,
                volume=volume,
                issue_number=issue_number,
                page_start=entry.page_number,
                raw_text=text,
                source_pdf=str(pdf_path)
            )
            articles.append(article)
            log.info(f"  ✓ [{article.section}] '{article.title[:50]}' — {len(article.raw_text)} chars")

        if articles:
            self._write_json(articles, pdf_path)

        return articles

    def _write_json(self, articles: list[Article], pdf_path: Path) -> None:
        """Escribe un JSON por número con todos los artículos extraídos."""
        from dataclasses import asdict
        out_dir = config.OUTPUT_DIR / pdf_path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (pdf_path.stem + ".json")
        data = [asdict(a) for a in articles]
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info(f"  → JSON: {out_path}")

    # ── Metadata ──────────────────────────────────────────────────────────────

    def _extract_metadata(self, md_text: str, pdf_path: "Path | None" = None) -> tuple[int, int, int, int]:
        """
        Extrae year, month, volume e issue_number del MD en una sola pasada.
        Patrón: 'Volume NNN, Number N, Month YYYY'
        Fallback: año del directorio padre del PDF, mes del stem.
          - stem MMNN (ej. 0101): mes = int(stem[:2])
          - stem YYYYMM (ej. 201601): mes = int(stem[4:6])
        Retorna (year, month, volume, issue_number) o (0, 0, 0, 0) si no encuentra.
        """
        m = re.search(
            r'Volume\s+(\d+),\s+Number\s+(\d+),\s+'
            r'(January|February|March|April|May|June|July|August|'
            r'September|October|November|December)\s+(\d{4})',
            md_text, re.IGNORECASE
        )
        if m:
            month = self.MONTHS.get(m.group(3).lower(), 0)
            year = int(m.group(4))
            if year and month:
                return year, month, int(m.group(1)), int(m.group(2))

        log.warning("  No se encontró metadata (Volume/Number/Month/Year) en el MD")

        # Fallback: extraer año y mes desde la ruta del PDF
        if pdf_path is not None:
            try:
                year = int(pdf_path.parent.name)
                stem = pdf_path.stem
                # Formato YYYYMM (ej. 201601): stem empieza con el año
                if len(stem) == 6 and stem[:4] == str(year):
                    month = int(stem[4:6])
                else:
                    # Formato MMNN (ej. 0101): mes = primeros 2 dígitos
                    month = int(stem[:2])
                if 1 <= month <= 12:
                    log.warning(f"  Fallback fecha desde ruta: year={year} month={month}")
                    return year, month, 0, 0
                else:
                    log.warning(f"  Fallback fecha: mes inválido ({month}) para stem={stem}")
            except (ValueError, IndexError) as e:
                log.warning(f"  Fallback fecha falló: {e}")

        return 0, 0, 0, 0

    # ── Mapa de spans ─────────────────────────────────────────────────────────

    def _build_span_map(self, md_text: str) -> dict[int, int]:
        return {
            int(m.group(1)): m.start()
            for m in re.finditer(r'<span id="page-(\d+)-0">', md_text)
        }

    # ── Extracción de autores ─────────────────────────────────────────────────

    def _extract_authors(self, text: str) -> list[str]:
        """
        Tres niveles:
        1. *By X* con asteriscos -> regex directo
        2. By X en linea sola (Title Case o ALLCAPS) -> regex directo
        3. By X pegado al lede -> Qwen NER
        """
        # Nivel 1: asteriscos
        m = re.search(r'\*(?:Interview )?[Bb]y ([^*]+)\*', text)
        if m:
            return self._split_authors(m.group(1))

        # Nivel 2: By X en linea propia
        m = re.search(r'(?m)^(?:Interview )?[Bb]y ([A-Za-z][^\n]+)$', text)
        if m:
            candidate = m.group(1).strip()
            # ALLCAPS: BY ALAN ROBOCK AND OWEN BRIAN TOON
            if candidate == candidate.upper():
                return self._split_authors(candidate.title().replace(' And ', ' and '))
            # Title Case: cada palabra empieza en mayúscula o es partícula
            # Acepta middle names: "Owen Brian Toon", "John D. Young"
            words = candidate.split()
            if all(w[0].isupper() or w.lower() in ('and', 'the', 'of', 'de', 'van', 'von', 'der') for w in words):
                return self._split_authors(candidate)

        # Nivel 3: By X pegado al lede -> Qwen
        m = re.search(r'[Bb]y ([A-Z].+)', text)
        if m:
            return self._extract_authors_qwen(m.group(0))

        return []

        words = line.split()
        if not words or not words[0][0].isupper():
            return []
        particles = {'y', 'de', 'del', 'la', 'los', 'las', 'van', 'von', 'der', 'and'}
        if all(w[0].isupper() or w.lower() in particles for w in words):
            return self._split_authors(re.sub(r'\s+y\s+', ' and ', line))
        return []

    def _split_authors(self, raw: str) -> list[str]:
        return [a.strip()[0].upper() + a.strip()[1:] if a.strip() else a.strip() for a in re.split(r',\s*|\s+and\s+', raw, flags=re.IGNORECASE) if a.strip()]

    def _extract_authors_qwen(self, text: str) -> list[str]:
        """Usa Qwen para extraer autores cuando el regex no puede separar nombre de lede."""
        import requests
        prompt = (
            "Extract only the author names from this text. "
            "Return a comma-separated list of full names, nothing else.\n\n"
            f"Text: {text[:300]}"
        )
        try:
            resp = requests.post(
                f"{config.OLLAMA_HOST}/api/generate",
                json={"model": config.OLLAMA_MODEL_MAIN, "prompt": prompt, "stream": False,
                      "options": {"temperature": 0, "num_predict": 64}},
                timeout=30
            )
            resp.raise_for_status()
            result = resp.json().get("response", "").strip()
            if not result or result.lower() in ("none", "no authors"):
                return []
            return self._split_authors(result)
        except Exception as e:
            log.warning(f"  Qwen author extraction failed: {e}")
            return []

    # ── Parseo del índice del MD — método unificado ───────────────────────────

    def _parse_index_from_md(self, md_text: str) -> list[ArticleIndex]:
        """
        Método unificado para extraer artículos FEATURES del índice del MD.

        Estrategia:
          1. Localizar bloque del índice: desde 'SCIENTIFIC AMERICAN Mes Año'
             o 'CONTENTS FEATURES' hasta 'CONTENTS DEPARTMENTS' o 'DEPARTMENTS'
          2. Aplicar regex que captura dos formatos:
             a) #{1,4} [**] NNN Título [**]   (con heading markdown)
             b) NNN Título                      (número al inicio de línea, sin #)
          3. Filtrar páginas DEPARTMENTS: páginas < DEPT_PAGE_THRESHOLD que
             aparecen después de haber visto páginas altas (≥ FEATURES_MIN_PAGE)
          4. Buscar span_id (#page-N-0) en la línea del título o en las
             siguientes hasta el próximo artículo
        """
        # Umbrales
        FEATURES_MIN_PAGE  = 34   # páginas de features siempre ≥ 34 en SciAm
        DEPT_PAGE_THRESHOLD = 34  # páginas < 34 tras ver páginas altas = departments
        DEPT_CUT_THRESHOLD  = 26  # umbral para detectar descenso a departments

        # ── 1. + 2. Extraer entradas directamente línea a línea ──────────────
        # Iterar el MD línea a línea aplicando los mismos patrones.
        # Elimina index_block y el límite artificial de 8000 chars.
        PAT_HEADING = re.compile(
            r'^#{1,4}\s+\*{0,2}(?:\[)?(\d{2,3})\s+([^\]\n]+?)(?:\]\(#(page-\d+-0)\))?\*{0,2}$'
        )
        PAT_BARE = re.compile(r'^(\d{2,3})\s+([A-Z].{3,})$')
        PAT_MIO  = re.compile(r'^[-*]\s*\|?\**\[?(\d{2,3})\s+([^\]]+)\]?\(#(page-\d+-0)\).*')

        candidates: list[tuple[int, int, str, str, str]] = []

        for line_m in re.finditer(r'(?m)^.*$', md_text):
            line = line_m.group(0)
            pos  = line_m.start()

            m = _BOLD_ENTRY.match(line)
            if m:
                page_num = int(m.group(1))
                title    = m.group(2).strip()
                if (10 <= page_num <= 200
                        and title != title.upper()
                        and not _DEPT_TITLES.match(title)
                        and any('*By ' in ln for ln in md_text[pos:pos + 800].split('\n')[:5])
                        and not any(c[1] == page_num or c[2] == title for c in candidates)):
                    # raw_line sin '*' inicial: _is_subentry toma '-' y '*' por subentrada de lista
                    candidates.append((pos, page_num, title, "", f"{page_num} {title}"))
                    continue

            m = PAT_HEADING.match(line)
            if m:
                page_num = int(m.group(1))
                title    = m.group(2).strip().strip('*').strip()
                span_id  = m.group(3) if m.group(3) else ""
                candidates.append((pos, page_num, title, span_id, line))
                continue

            m = PAT_MIO.match(line)
            if m:
                page_num = int(m.group(1))
                title    = m.group(2).strip().strip('*').strip()
                if not any(abs(c[0] - pos) < 5 for c in candidates):
                    candidates.append((pos, page_num, title, m.group(3), line))
                continue

            m = PAT_BARE.match(line)
            if m:
                page_num = int(m.group(1))
                title    = m.group(2).strip()
                if not any(abs(c[0] - pos) < 5 for c in candidates):
                    candidates.append((pos, page_num, title, "", line))
            

        if not candidates:
            log.warning("  No se encontraron entradas en el índice")
            return [], 0

        # Patrón D: artículos sin número — buscar "Título By Autor" entre candidatos
        candidates.sort(key=lambda x: x[0])
        extra = []
        boundaries = [c[0] for c in candidates] + [len(md_text)]
        for i in range(len(boundaries) - 1):
            segment = md_text[boundaries[i]:boundaries[i + 1]]
            for line in segment.split('\n'):
                stripped = line.strip()
                m = re.match(r'^(?!By\s)(?!\d{2,3}\s)(.+?)\s+[Bb]y\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,4})$', stripped)
                if not m:
                    continue
                title_line = m.group(1).strip().strip('*').strip('#').strip()
                title_line = re.sub(r'^\d+\s+', '', title_line).strip()
                if (title_line
                        and title_line != title_line.upper()
                        and not title_line.endswith('.')
                        and len(title_line.split()) >= 2):
                    pos_in_block = boundaries[i] + segment.find(stripped)
                    if not any(abs(c[0] - pos_in_block) < 5 for c in candidates + extra):
                        extra.append((pos_in_block, 0, title_line, "", stripped))
        candidates.extend(extra)

        # Ordenar por posición en el bloque
        candidates.sort(key=lambda x: x[0])

        # ── Descartar subsecciones de lista (PAT_MIO) dentro de rango de artículo padre ──
        # Una entrada de lista (raw_line empieza con '- ' o '* ') cuya página
        # cae en (page_padre, page_siguiente_heading) es subsección, no artículo.
        heading_pages = [
            c[1] for c in candidates
            if c[1] > 0 and not c[4].lstrip().startswith(('-', '*'))
        ]
        def _is_subentry(page_num: int, raw_line: str) -> bool:
            if not raw_line.lstrip().startswith(('-', '*')):
                return False
            if page_num == 0:
                return False
            # Buscar el heading anterior y el siguiente
            lower = [p for p in heading_pages if p < page_num]
            upper = [p for p in heading_pages if p > page_num]
            if not lower:
                return False
            prev_h = max(lower)
            next_h = min(upper) if upper else page_num + 999
            return prev_h < page_num < next_h

        candidates = [
            c for c in candidates
            if not _is_subentry(c[1], c[4])
        ]

        # ── 3. Filtrar por secuencia creciente de páginas ────────────────────
        # Primero descartar cabeceras ALLCAPS y páginas fuera de rango
        pre_filtered = []
        for pos, page_num, title, span_id, raw_line in candidates:
            if title == title.upper() and len(title) > 3:
                log.debug(f"  Descartado (allcaps): '{title[:40]}'")
                continue
            if page_num != 0 and (page_num < 10 or page_num > 200):
                continue
            pre_filtered.append((pos, page_num, title, span_id, raw_line))

        # Aplicar lógica de secuencia creciente:
        # Cortar en el primer descenso donde la página baja de DEPT_CUT_THRESHOLD.
        # Descensos donde ambas páginas son >= DEPT_CUT_THRESHOLD son artefactos
        # de layout (columnas del índice) y se ignoran.
        numbered = [(i, c) for i, c in enumerate(pre_filtered) if c[1] > 0]
        cut_idx = len(pre_filtered)  # por defecto, todos pasan
        if numbered:
            prev_page = 0
            for orig_idx, c in numbered:
                page_num = c[1]
                if prev_page and page_num < prev_page:
                   if page_num < DEPT_CUT_THRESHOLD:
                        cut_idx = orig_idx
                        break
                prev_page = page_num

        filtered = pre_filtered[:cut_idx]

        # ── 4. Buscar span_id en líneas siguientes si no está en la misma ─────
        def find_span_after(pos: int, next_pos: int) -> str:
            """Busca #page-N-0 en el bloque entre pos y next_pos."""
            snippet = md_text[pos:next_pos]
            sm = re.search(r'\(#(page-\d+-0)\)', snippet)
            return sm.group(1) if sm else ""

        entries = []
        for i, (pos, page_num, title, span_id, raw_line) in enumerate(filtered):
            next_pos = filtered[i + 1][0] if i + 1 < len(filtered) else len(md_text)

            if not span_id:
                span_id = find_span_after(pos, next_pos)

            # Sección: heading anterior no numérico (excluir títulos de artículos conocidos)
            known_titles = [c[2] for c in filtered]
            section = self._find_section_before(md_text, pos, known_titles)

            # Autores
            authors = self._extract_authors(raw_line)
            if not authors:
                snippet = md_text[pos:next_pos]
                authors = self._extract_authors(snippet[:300])

            entries.append(ArticleIndex(
                title=self._clean_title(title),
                section=section,
                page_number=page_num,
                span_id=span_id,
                authors=authors,
            ))
            log.info(f"  índice: p{page_num} span='{span_id}' '{self._clean_title(title)[:40]}'")

        index_end = filtered[-1][0] if filtered else (candidates[-1][0] if candidates else 0)
        log.info(f" index_end={index_end}")
        return entries, index_end

    def _find_section_before(self, block: str, pos: int, known_titles: list[str] = None) -> str:
        """Retorna el heading de sección inmediatamente anterior a pos.

        Intento 1: último heading con # que no sea artículo.
        Intento 2: línea de texto no numérica inmediatamente anterior al título
                   (para índices sin # en las categorías, e.g. 2011/0401).
        """
        preceding = block[:pos]

        def _is_valid_section(candidate: str) -> bool:
            candidate = re.sub(r'^\d+\s+', '', candidate).strip().strip('*').strip()
            if not candidate:
                return False
            if re.search(
                r'FEATURES|DEPARTMENTS|ON THE COVER|CONTENTS|SCIENTIFIC AMERICAN',
                candidate, re.IGNORECASE
            ):
                return False
            if len(candidate) >= 40:
                return False
            if known_titles and any(
                candidate.lower() == t[:len(candidate)].lower()
                for t in known_titles
            ):
                return False
            return True

        # Buscar en ventana próxima (máx 6 líneas atrás): heading con # o texto plano corto.
        # No se propaga hacia atrás más allá del primer contenido no vacío encontrado.
        lines = preceding.split('\n')
        for line in reversed(lines[-6:]):
            stripped = line.strip()
            if not stripped:
                continue
            # Si empieza con número, es el artículo anterior — parar
            if re.match(r'^\d', stripped):
                break
            # Limpiar markdown
            clean = re.sub(r'^#{1,4}\s*', '', stripped).strip('*').strip()
            if _is_valid_section(clean):
                return re.sub(r'^\d+\s+', '', clean).strip().title()
            # Contenido no válido como sección — parar (no seguir subiendo)
            break

        return ""

    # ── Partir MD en bloques ──────────────────────────────────────────────────

    def _split_md_by_articles(
        self, md_text: str, span_map: dict[int, int], entries: list[ArticleIndex],
        index_end: int = 0
    ) -> list[tuple[ArticleIndex, str]]:

        # Calcular body_start:
        # - Con spans en el índice: posición mínima de esos spans (fiable)
        # - Sin spans: index_end (fin del bloque del índice)
        body_start = None
        for entry in entries:
            if entry.span_id:
                p = md_text.find(f'<span id="{entry.span_id}">')
                if p != -1 and (body_start is None or p < body_start):
                    body_start = p
        if body_start is None:
            body_start = index_end if index_end > 0 else len(md_text) // 10
        log.info(f"  body_start={body_start}")

        positions = []
        for entry in entries:
            if entry.span_id:
                anchor = f'<span id="{entry.span_id}">'
                pos = md_text.find(anchor)
                log.info(f"  anchor '{entry.span_id}' → pos={pos}")
                if pos == -1:
                    log.warning(f"  Span '{entry.span_id}' no encontrado para '{entry.title[:40]}'")
            else:
                # Sin span: buscar el primer span con número > page_number (next-span logic)
                pos = self._find_anchor_next_span(span_map, entry.page_number)
                if pos != -1:
                    # Validar que el título arranca en los primeros 10 chars de alguna línea
                    snippet = md_text[pos:pos + 500]
                    title_start = entry.title[:20].lower()
                    title_found = any(
                        title_start in line[:10 + len(title_start)].lower()
                        for line in snippet.splitlines()
                        if line.strip()
                    )
                    if not title_found:
                        log.warning(f"  next-span p{entry.page_number} pos={pos} no contiene titulo -- reintentando por titulo")
                        pos = self._search_by_title(md_text, body_start, entry.title, entry.authors)
                        if pos != -1:
                            log.info(f"  next-span-fix titulo '{entry.title[:40]}' -> pos={pos}")
                        else:
                            log.warning(f"  next-span-fix fallido para '{entry.title[:40]}'")
                    else:
                        log.info(f"  next-span p{entry.page_number} -> pos={pos}")
                else:
                    # Fallback 1: scoring heurístico por proximidad de página
                    pos = self._find_anchor_with_scoring(md_text, span_map, entry.page_number)
                    if pos != -1:
                        log.info(f"  scoring '{entry.title[:40]}' → pos={pos}")
                    else:
                        # Fallback 2: búsqueda por título
                        pos = self._search_by_title(md_text, body_start, entry.title, entry.authors)
                        if pos != -1:
                            log.info(f"  título encontrado '{entry.title[:40]}' → pos={pos}")
                        else:
                            log.warning(f"  Título/autor no encontrado en cuerpo para '{entry.title[:40]}' (p{entry.page_number})")
                            page_pat = re.compile(r'!\[\]\(_page_(\d+)_(?:Picture|Figure)[^)]+\)')
                            for img_m in page_pat.finditer(md_text[body_start:]):
                                img_page = int(img_m.group(1))
                                if img_page >= entry.page_number - 8:
                                    pos = body_start + img_m.start()
                                    log.info(f"  imagen-fallback p{entry.page_number} '{entry.title[:40]}' → pos={pos}")
                                    break
            positions.append((entry, pos))

        # -- Paso 1.5: validar orden creciente de posiciones ------------------
        # Las posiciones deben respetar el orden de paginas del indice.
        # Si una posicion es <= la del articulo anterior, el next-span aterrizo
        # en el articulo equivocado -- descartar y reintentar con search_by_title.
        validated = []
        prev_valid_pos = body_start
        for entry, pos in positions:
            if pos != -1 and pos < prev_valid_pos:
                log.warning(f"  pos {pos} viola orden (prev={prev_valid_pos}) para '{entry.title[:40]}' -- reintentando por titulo")
                pos = self._search_by_title(md_text, prev_valid_pos, entry.title, entry.authors)
                if pos != -1:
                    log.info(f"  orden-fix titulo '{entry.title[:40]}' -> pos={pos}")
                else:
                    log.warning(f"  orden-fix fallido para '{entry.title[:40]}'")
            if pos != -1:
                prev_valid_pos = pos
            validated.append((entry, pos))
        positions = validated

        # Resolver artículos no encontrados: usar la línea siguiente al autor del artículo anterior
        resolved = []
        for i, (entry, pos) in enumerate(positions):
            if pos == -1 and i > 0:
                # Buscar la última ocurrencia del autor del artículo anterior en el cuerpo
                prev_entry, prev_start = positions[i - 1]
                prev_pos = -1
                for author in (prev_entry.authors or []):
                    # Buscar la ÚLTIMA ocurrencia del nombre del autor (sin By)
                    # desde el inicio del artículo anterior — puede estar en
                    # referencias bibliográficas al final del artículo
                    search_from_prev = prev_start if prev_start != -1 else body_start
                    author_pat = re.escape(author)
                    last_m = None
                    for m in re.finditer(author_pat, md_text[search_from_prev:], re.IGNORECASE):
                        last_m = m
                    if last_m:
                        prev_pos = search_from_prev + last_m.end()
                        break
                if prev_pos != -1:
                    # Avanzar hasta la siguiente línea
                    nl = md_text.find('\n', prev_pos)
                    new_pos = nl + 1 if nl != -1 else prev_pos
                    log.info(f"  fallback autor anterior: '{entry.title[:40]}' → pos={new_pos}")
                    resolved.append((entry, new_pos))
                else:
                    log.warning(f"  No se pudo resolver posición para '{entry.title[:40]}'")
            else:
                resolved.append((entry, pos))
        positions = resolved

        found = [(e, p) for e, p in positions if p != -1]
        found.sort(key=lambda x: x[1])

        # Resolver colisiones: dos entradas con la misma posicion
        deduped: list[tuple] = []
        seen_positions: set[int] = set()
        for entry, pos in found:
            if pos not in seen_positions:
                seen_positions.add(pos)
                deduped.append((entry, pos))
            else:
                # Colision: buscar por titulo/autor desde pos+1 para encontrar
                # la siguiente ocurrencia real (no la que ya está ocupada)
                new_pos = self._search_by_title(md_text, pos + 1, entry.title, entry.authors)
                if new_pos != -1 and new_pos not in seen_positions:
                    seen_positions.add(new_pos)
                    deduped.append((entry, new_pos))
                    log.info(f"  colision resuelta: '{entry.title[:40]}' pos={new_pos}")
                elif new_pos in seen_positions:
                    log.warning(f"  colision no resuelta '{entry.title[:40]}', descartado")
                else:
                    log.warning(f"  colision: titulo '{entry.title[:40]}' no encontrado")
        found = sorted(deduped, key=lambda x: x[1])

        # Limite duro: primer DEPARTMENTS que aparece despues del ultimo articulo
        last_pos = found[-1][1] if found else 0
        dept_match = re.search(
            r'#{1,4}\s+\*{0,2}(?:DEPARTMENTS|DEPARTMENTS)\*{0,2}',
            md_text[last_pos:], re.IGNORECASE
        )
        departments_limit = (last_pos + dept_match.start()) if dept_match else len(md_text)

        blocks = []
        for i, (entry, start) in enumerate(found):
            end = found[i + 1][1] if i + 1 < len(found) else departments_limit
            end = min(end, departments_limit)
            block = md_text[start:end]
            if len(block) > self.MAX_BLOCK_CHARS:
                block = block[:self.MAX_BLOCK_CHARS]
            blocks.append((entry, block))

        return blocks

    def _find_anchor_next_span(self, span_map: dict[int, int], page_number: int) -> int:
        """
        Retorna la posición en el MD del primer span cuyo número de página
        es estrictamente mayor que page_number.
        Ej: artículo en página 50 → busca el span page-51-0, page-52-0, ...
        hasta encontrar el primero que exista en el span_map.
        Retorna -1 si no hay ninguno.
        """
        next_page = min(
            (p for p in span_map if p > page_number),
            default=None
        )
        if next_page is None:
            return -1
        return span_map[next_page]

    def _find_anchor_with_scoring(
        self, md_text: str, span_map: dict[int, int], page_number: int
    ) -> int:
        candidates = []
        for offset in range(-2, 8):
            candidate_page = page_number + offset
            if candidate_page not in span_map:
                continue
            pos = span_map[candidate_page]
            snippet = md_text[pos:pos + 600]

            if re.search(r'</span>\s*\n+\s*#', snippet):
                score = 3
            elif re.search(r'</span>\s*\n+\s*[A-Z]{3,}', snippet):
                score = 3
            elif re.search(r'</span>\s*\n+\s*[A-Z]', snippet):
                score = 2
            else:
                score = 1

            candidates.append((score, -abs(offset), pos))

        if not candidates:
            return -1

        candidates.sort(reverse=True)
        log.info(f"  scoring p{page_number} → pos={candidates[0][2]} (page {page_number + (-candidates[0][1])})")
        return candidates[0][2]

    def _search_by_title(self, md_text: str, search_from: int, title: str,
                          authors: list = None) -> int:
        """
        Busca titulo en cuerpo del MD desde search_from. El título debe estar
        al inicio de línea (opcionalmente precedido de #, *, <span...>).
        Cuatro intentos:
          1. Titulo completo exacto (case-insensitive), inicio de línea
          2. Primeros 20 chars, inicio de línea
          3. Regex tolerante: palabras cortas (<=3 chars) son opcionales, inicio de línea
          4. By autor (si se pasan autores y los anteriores fallan)
        Retorna posicion absoluta en md_text, o -1 si no encuentra.
        """
        # Prefijo de inicio de línea: opcional #+ *+ y/o <span...></span>
        LINE_START = r'(?m)^(?:#{1,4}\s+)?(?:\*{1,2})?(?:<span[^>]*></span>\s*)?'
        text = md_text[search_from:]

        # Intento 1: titulo completo, inicio de línea
        tm = re.search(LINE_START + re.escape(title), text, re.IGNORECASE)
        if tm:
            return search_from + tm.start()
        # Intento 2: primeros 20 chars, inicio de línea
        tm = re.search(LINE_START + re.escape(title[:20]), text, re.IGNORECASE)
        if tm:
            return search_from + tm.start()
        # Intento 3: palabras cortas opcionales, inicio de línea
        tokens = []
        for w in title.split():
            if len(w) <= 3:
                tokens.append(r'(?:\s+\S+)?')
            else:
                tokens.append(re.escape(w))
        fuzzy_pat = LINE_START + r'\s*'.join(tokens)
        tm = re.search(fuzzy_pat, text, re.IGNORECASE)
        if tm:
            return search_from + tm.start()
        # Intento 4: buscar "By autor" en el cuerpo
        if authors:
            for author in authors:
                author_pat = r'[Bb]y\s+' + re.escape(author)
                tm = re.search(author_pat, text, re.IGNORECASE)
                if tm:
                    return search_from + tm.start()
        return -1


    # ── Limpieza del bloque MD → texto plano ──────────────────────────────────

    def _clean_title(self, title: str) -> str:
        """Elimina markdown residual de títulos extraídos del índice."""
        for ch in ('#', '*', '[', ']'):
            title = title.replace(ch, '')
        return title.strip()

    def _clean_block(self, block: str) -> str:
        """
        Convierte un bloque MD a texto plano limpio.
        Elimina: spans, imágenes, markdown, headers/footers, URLs, números de página.
        """
        text = block

        # Eliminar spans de página
        text = re.sub(r'<span[^>]*></span>', '', text)

        # Eliminar referencias a imágenes
        text = re.sub(r'!\[.*?\]\(.*?\)', '', text)

        # Eliminar links markdown manteniendo el texto del link
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

        # Eliminar markdown (negrita, cursiva, headings)
        text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

        # Eliminar URLs sueltas
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)

        # Eliminar headers/footers típicos de ScAm
        text = re.sub(r'Scientific American,?\s+\w+ \d{4}', '', text, flags=re.IGNORECASE)
        text = re.sub(r'©\s*\d{4}\s*Scientific American', '', text, flags=re.IGNORECASE)
        text = re.sub(r'ScientificAmerican\.com\S*', '', text, flags=re.IGNORECASE)

        # Eliminar números de página sueltos (línea con solo un número)
        text = re.sub(r'^\s*\d{1,3}\s*$', '', text, flags=re.MULTILINE)

        # Normalizar espacios y líneas vacías
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = text.strip()

        return text


# ── Test ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse as ap
    MARKER_OUTPUT_BASE = Path(config.MARKER_OUTPUT_BASE)
    cli = ap.ArgumentParser()
    cli.add_argument("--year", type=int, required=True)
    cli.add_argument("--stem", type=str, default=None, help="Nombre del PDF sin extensión, e.g. 0101. Sin --stem procesa todo el año.")
    args = cli.parse_args()

    parser = SciAmParser()

    if args.stem:
        # Modo individual
        century    = str(args.year)[:2] + "00"
        pdf_path   = Path(config.PDF_DIR_EN) / century / f"{args.year}/{args.stem}.pdf"
        marker_dir = MARKER_OUTPUT_BASE / f"{args.year}/{args.stem}"
        articles = parser.parse(pdf_path, marker_dir)
        if articles:
            print(f"OK {len(articles)} artículos")
            sys.exit(0)
        else:
            print(f"ERROR sin artículos")
            sys.exit(1)
    else:
        # Modo batch: procesar todos los PDFs del año
        century = str(args.year)[:2] + "00"
        pdf_dir = Path(config.PDF_DIR_EN) / century / str(args.year)
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        if not pdfs:
            print(f"No se encontraron PDFs en {pdf_dir}")
            sys.exit(1)
        errors = 0
        for pdf_path in pdfs:
            stem = pdf_path.stem
            marker_dir = MARKER_OUTPUT_BASE / f"{args.year}/{stem}"
            articles = parser.parse(pdf_path, marker_dir)
            if articles:
                print(f"OK {stem}: {len(articles)} artículos")
            else:
                print(f"ERROR {stem}: sin artículos")
                errors += 1
        sys.exit(0 if errors == 0 else 1)
