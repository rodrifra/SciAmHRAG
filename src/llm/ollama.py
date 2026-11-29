"""
src/llm/ollama.py
Cliente wrapper para Ollama — texto únicamente (MVP).
Modelos: Qwen3 30B Q4_K_M (limpieza + extracción conceptos)
"""

import logging
import requests
from typing import Optional

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import (
    OLLAMA_HOST,
    OLLAMA_MODEL_CLEAN,
    PIPELINE_TIMEOUT_SEC,
)

log = logging.getLogger(__name__)

_GENERATE_URL = f"{OLLAMA_HOST}/api/generate"
_CHAT_URL     = f"{OLLAMA_HOST}/api/chat"


# ---------------------------------------------------------------------------
# Primitiva base
# ---------------------------------------------------------------------------

def _call(
    prompt: str,
    model: str,
    think: bool = False,
    temperature: float = 0.0,
    timeout: int = PIPELINE_TIMEOUT_SEC,
    num_ctx: int = 24576,
    stream: bool = False,
):
    """
    Llama a /api/generate.
    stream=False (default): retorna str completo.
    stream=True: retorna generator que yield-ea tokens según llegan.
    think=False: añade /no_think al inicio del prompt (desactiva CoT).
    think=True:  deja que Qwen3 emita <think>...</think> — para trazabilidad futura.
    """
    directive = "" if think else "/no_think\n"
    full_prompt = directive + prompt

    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }

    if stream:
        return _call_stream(payload, think=think, timeout=timeout)
    else:
        return _call_blocking(payload, think=think, timeout=timeout)


def _call_blocking(payload: dict, think: bool, timeout: int) -> str:
    try:
        r = requests.post(_GENERATE_URL, json=payload, timeout=timeout)
        r.raise_for_status()
        response = r.json().get("response", "").strip()

        if think:
            import re
            think_block = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
            if think_block:
                log.debug("CoT block:\n%s", think_block.group(1))
                response = response[think_block.end():].strip()

        return response

    except requests.exceptions.Timeout:
        log.error("Ollama timeout (%ss)", timeout)
        raise
    except requests.exceptions.RequestException as e:
        log.error("Ollama request error: %s", e)
        raise


def _call_stream(payload: dict, think: bool, timeout: int):
    """
    Generator: yield-ea tokens según llegan desde Ollama.
    Si think=True, descarta el bloque <think>...</think> antes de hacer yield.
    """
    import json as _json
    import re as _re

    try:
        with requests.post(
            _GENERATE_URL, json=payload, timeout=timeout, stream=True
        ) as r:
            r.raise_for_status()
            in_think = False
            think_buf = ""

            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    chunk = _json.loads(line)
                except _json.JSONDecodeError:
                    continue

                token = chunk.get("response", "")
                if not token:
                    continue

                if think:
                    # Filtrar bloque <think>...</think> en streaming
                    think_buf += token
                    if "<think>" in think_buf and not in_think:
                        in_think = True
                    if in_think:
                        if "</think>" in think_buf:
                            in_think = False
                            after = think_buf.split("</think>", 1)[1]
                            think_buf = ""
                            if after:
                                yield after
                        continue
                    else:
                        yield think_buf
                        think_buf = ""
                else:
                    yield token

                if chunk.get("done"):
                    break

    except requests.exceptions.Timeout:
        log.error("Ollama stream timeout (%ss)", timeout)
        raise
    except requests.exceptions.RequestException as e:
        log.error("Ollama stream error: %s", e)
        raise


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def clean_text(
    raw_text: str,
    title: str = "",
    authors: list[str] = None,
    think: bool = False,
) -> str:
    """
    Limpieza de texto pre-chunking con Qwen3.
    Equivalente a lo que hace cleaner.py pero como función reutilizable.
    """
    authors_str = ", ".join(authors) if authors else ""
    prompt = (
        "You are a scientific text cleaning assistant.\n"
        "Clean the following article text for use in a knowledge graph pipeline.\n"
        "Remove: headers, footers, page numbers, author biographies, "
        "advertisement text, and formatting artifacts.\n"
        "Preserve: all scientific content, citations, and technical terminology.\n"
        "Return only the cleaned text, no explanations.\n\n"
        f"Title: {title}\n"
        f"Authors: {authors_str}\n\n"
        f"Text:\n{raw_text}"
    )
    return _call(prompt, model=OLLAMA_MODEL_CLEAN, think=think, timeout=600)


def extract_concepts(
    text: str,
    title: str = "",
    ontology_classes: list[str] = None,
    think: bool = False,
) -> str:
    """
    Extracción de conceptos científicos con Qwen3.
    Retorna string JSON — el parsing lo hace el caller (Fase 4).
    ontology_classes: lista de clases válidas de la ontología para guiar la extracción.
    """
    classes_str = ", ".join(ontology_classes) if ontology_classes else ""
    prompt = (
            "You are a scientific knowledge extraction assistant.\n"
            "Extract scientific concepts from the following article text.\n"
            "For each concept provide: name, ontology_class, and relation to the article "
            "(one of: about, discusses, has_primary_area).\n"
            "Also identify relations between concepts (relates_to, subtopic_of).\n\n"
            "CRITICAL: For ontology_class you MUST use ONLY the exact class names listed below. "
            "No variations, no synonyms, no new classes. If a concept does not fit any class exactly, "
            "use the closest parent class from the list. Do not invent class names.\n\n"
            f"ALLOWED ontology classes (use these exact strings only): {classes_str}\n\n"
            f"Article title: {title}\n\n"
            f"Text:\n{text}\n\n"
            "Respond ONLY with a JSON object, no preamble, no markdown:\n"
            '{"concepts": [{"name": str, "ontology_class": str, "relation": str}], '
            '"concept_relations": [{"source": str, "target": str, "type": str}]}'
    )
    return _call(prompt, model=OLLAMA_MODEL_CLEAN, think=think, timeout=600)


def generate_answer(
    query: str,
    results: list,
    think: bool = False,
    stream: bool = False,
    language: str = "en",
):
    """
    Genera una respuesta en lenguaje natural a partir de la query y los
    top SearchResults recuperados por el pipeline RAG.

    Cada result aporta: título, fecha, autores y chunk_content (mejor chunk).
    num_ctx ajustado a 8192 — suficiente para 5 chunks (~3-4K tokens) + respuesta.

    V2: pasar artículos completos (todos los chunks) para síntesis extendida.
    """
    if not results:
        return "No relevant articles found for this query."

    context_blocks = []
    for i, r in enumerate(results, 1):
        authors_str = ", ".join(r.authors) if r.authors else "—"
        block = (
            f"[{i}] {r.title} ({r.issue_date}) — {authors_str}\n"
            f"{r.chunk_content.strip()}"
        )
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    prompt = (
        "You are a scientific knowledge assistant. "
        "Answer the question below using ONLY the provided article excerpts. "
        "Be accurate and concise. Cite articles by their number [N] inline when relevant. "
        "If the excerpts do not contain enough information to answer, say so explicitly.\n\n"
        "After your answer, add a 'Sources:' section listing each cited article as:\n"
        "  [N] Title — Scientific American, Date — Authors\n\n"
        f"Question: {query}\n\n"
        f"Article excerpts:\n{context}\n\n"
        f"Answer (respond in {language}):"
    )

    return _call(
        prompt,
        model=OLLAMA_MODEL_CLEAN,
        think=think,
        temperature=0.1,
        timeout=120,
        stream=stream,
    )


def generate_summary(
    article_id: str,
    chunks: list[tuple[int, str]],
    title: str = "",
    authors: list[str] = None,
    issue_date: str = "",
    think: bool = False,
    stream: bool = False,
    language: str = "en",
):
    """
    Genera un resumen de un artículo completo a partir de sus chunks ordenados.

    chunks: lista de (chunk_order, content) ordenada por chunk_order.
    num_ctx=8192 — suficiente para un artículo completo (~4-6K tokens) + respuesta.
    """
    if not chunks:
        return "No content available for this article."

    full_text = "\n\n".join(content for _, content in chunks)
    authors_str = ", ".join(authors) if authors else "—"

    prompt = (
        "You are a scientific knowledge assistant. "
        "Write a comprehensive summary of the following article. "
        "Cover the main findings, methodology, and significance. "
        "Be accurate and use clear language accessible to an informed reader.\n\n"
        f"Title: {title}\n"
        f"Authors: {authors_str}\n"
        f"Date: {issue_date}\n\n"
        f"Article text:\n{full_text}\n\n"
        f"Summary (respond in {language}):"
    )

    return _call(
        prompt,
        model=OLLAMA_MODEL_CLEAN,
        think=think,
        temperature=0.1,
        timeout=180,
        num_ctx=8192,
        stream=stream,
    )


def generate_synthesis(
    query: str,
    articles: dict[str, dict],
    labels: dict[str, int] | None = None,
    think: bool = False,
    stream: bool = False,
    language: str = "en",
):
    """
    Genera una síntesis comparativa de varios artículos completos.

    articles: dict article_id → {
        "title": str, "authors": list[str], "issue_date": str,
        "chunks": list[tuple[int, str]]   # (chunk_order, content) ordenado
    }
    num_ctx=32768 — para varios artículos completos (~15-20K tokens) + respuesta.
    """
    if not articles:
        return "No articles provided for synthesis."

    context_blocks = []
    for i, (aid, meta) in enumerate(articles.items(), 1):
        label = labels[aid] if labels else i
        authors_str = ", ".join(meta.get("authors", [])) or "—"
        full_text = "\n\n".join(
            content for _, content in meta.get("chunks", [])
        )
        block = (
            f"[{label}] {meta.get('title', aid)} "
            f"({meta.get('issue_date', '')}) — {authors_str}\n\n"
            f"{full_text}"
        )
        context_blocks.append(block)

    context = "\n\n---\n\n".join(context_blocks)

    query_section = (
        f"Focus the synthesis on: {query}\n\n" if query else ""
    )

    prompt = (
        "You are a scientific knowledge assistant. "
        "Synthesize the following articles into a coherent comparative analysis. "
        "Identify agreements, contradictions, complementary findings, and evolution "
        "of ideas across articles. Cite articles by their number [N] inline.\n\n"
        f"{query_section}"
        f"Articles:\n{context}\n\n"
        "After your synthesis, add a 'Sources:' section listing each article as:\n"
        "  [N] Title — Scientific American, Date — Authors\n\n"
        f"Synthesis (respond in {language}):"
    )

    return _call(
        prompt,
        model=OLLAMA_MODEL_CLEAN,
        think=think,
        temperature=0.1,
        timeout=300,
        num_ctx=32768,
        stream=stream,
    )


def generate_intent(
    user_message: str,
    available_articles: list[dict],
) -> dict:
    """
    Interpreta la intención del usuario en lenguaje natural y devuelve
    una acción estructurada.

    available_articles: lista de dicts con keys article_id, title, authors, issue_date
        (los top-K del turno anterior, o [] si no hay contexto previo).

    Retorna dict con una de estas estructuras:
        {"action": "search",    "query": str, "language": str}
        {"action": "summarize", "article_ids": [str], "language": str}
        {"action": "synthesize","article_ids": [str, ...], "query": str, "language": str}
        {"action": "open_pdf",  "article_ids": [str], "language": str}
        {"action": "clarify",   "response": str, "language": str}
        {"action": "none",      "response": str, "language": str}
    """
    import json as _json

    articles_str = ""
    if available_articles:
        lines = []
        for i, a in enumerate(available_articles, 1):
            authors = ", ".join(a.get("authors", [])) or "—"
            lines.append(
                f"  [{i}] article_id={a['article_id']} | "
                f"title=\"{a['title']}\" | "
                f"authors={authors} | date={a.get('issue_date', '')}"
            )
        articles_str = "Currently available articles:\n" + "\n".join(lines)
    else:
        articles_str = "No articles available yet (no prior search in this session)."

    prompt = (
        "You are an intent parser for a scientific article search system.\n"
        "Analyze the user message and return a JSON object describing the action to take.\n\n"
        "Possible actions:\n"
        '  {"action": "search",    "query": "<search query>", "language": "<lang>"}\n'
        '  {"action": "summarize", "article_ids": ["<id>"], "language": "<lang>"}\n'
        '  {"action": "synthesize","article_ids": ["<id1>", "<id2>", ...], "query": "<optional focus>", "language": "<lang>"}\n'
        '  {"action": "open_pdf",  "article_ids": ["<id>"], "language": "<lang>"}\n'
        '  {"action": "clarify",   "response": "<question to ask the user>", "language": "<lang>"}\n'
        '  {"action": "none",      "response": "<message to show the user>", "language": "<lang>"}\n\n'
        "Rules:\n"
        "- Use 'search' when the user wants to find articles on a topic.\n"
        "- Use 'summarize' when the user wants a summary of one article "
        "(match by number, title fragment, or author name against available articles).\n"
        "- Use 'synthesize' when the user wants a comparison or synthesis of multiple articles.\n"
        "- Use 'open_pdf' when the user wants to open, read, download, or access the original PDF.\n"
        "- Use 'clarify' when the intent is ambiguous and a follow-up question would help.\n"
        "- Use 'none' when the message is off-topic or cannot be handled.\n"
        "- The 'query' field for 'search' action MUST always be in English, "
        "regardless of the language the user wrote in. Translate if necessary.\n"
        "- The 'query' field MUST be concise keywords only (2-6 words), NOT a descriptive phrase. "
        "Good: 'laser photonics optics'. Bad: 'articles related to light'.\n"
        "- Always add a 'language' field with the ISO 639-1 code of the user message language "
        "(e.g. 'es', 'en', 'fr', 'de'). Default 'en' if uncertain.\n"
        "- The 'response' field (for 'clarify' and 'none' actions) MUST be written "
        "in the same language as the user message.\n"
        "- If the user refers to articles by number (e.g. 'article 2'), "
        "title fragment, or author, resolve to the correct article_id.\n\n"
        f"{articles_str}\n\n"
        f"User message: {user_message}\n\n"
        "Respond ONLY with a JSON object, no preamble, no markdown backticks."
    )

    try:
        raw = _call(
            prompt,
            model=OLLAMA_MODEL_CLEAN,
            think=False,
            temperature=0.0,
            timeout=30,
            num_ctx=4096,
        )
        # Limpiar posibles backticks residuales
        raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return _json.loads(raw)
    except (_json.JSONDecodeError, Exception) as e:
        log.warning("generate_intent parse error: %s | raw=%r", e, raw if 'raw' in dir() else "")
        return {"action": "none", "response": "No pude entender la petición. Por favor, inténtalo de nuevo.", "language": "es"}


def health_check() -> bool:
    """Verifica que Ollama responde y el modelo está disponible."""
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        # Comparar sin tag o con tag
        available = any(
            m == OLLAMA_MODEL_CLEAN or m.startswith(OLLAMA_MODEL_CLEAN + ":")
            for m in models
        )
        if not available:
            log.warning("Modelo %s no encontrado en Ollama. Disponibles: %s",
                        OLLAMA_MODEL_CLEAN, models)
        return available
    except requests.exceptions.RequestException as e:
        log.error("Ollama health check failed: %s", e)
        return False

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    ok = health_check()
    print(f"Ollama health: {'OK' if ok else 'FAIL'}")

