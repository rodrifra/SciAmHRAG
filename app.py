"""
app.py — Interfaz Gradio para SciAm Knowledge Graph
"""

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

import gradio as gr
from src.query.rag import RAGPipeline
from src.llm.ollama import generate_answer

from pathlib import Path
from config import PDF_DIR_EN

# Directorio base de PDFs — registrado en allowed_paths de Gradio
_PDF_BASE = str(PDF_DIR_EN)

print("Loading RAGPipeline...")
pipeline = RAGPipeline()
print("Ready.")


def _results_to_state(results: list) -> list[dict]:
    """Convierte SearchResult a dicts serializables para gr.State."""
    return [
        {
            "article_id": r.article_id,
            "title":      r.title,
            "language":   r.language,
            "issue_date": r.issue_date,
            "authors":    r.authors,
            "fused_score": r.fused_score,
            "pdf_path":   r.pdf_path,
        }
        for r in results
    ]


def _results_to_available(results: list) -> list[dict]:
    """Para generate_intent — funciona tanto con dicts como con SearchResult."""
    out = []
    for r in results:
        if isinstance(r, dict):
            out.append({"article_id": r["article_id"], "title": r["title"],
                        "authors": r["authors"], "issue_date": r["issue_date"],
                        "pdf_path": r.get("pdf_path", "")})
        else:
            out.append({"article_id": r.article_id, "title": r.title,
                        "authors": r.authors, "issue_date": r.issue_date,
                        "pdf_path": r.pdf_path})
    return out


def _pdf_url(pdf_path: str) -> str:
    """Genera URL para servir el PDF via Gradio."""
    if not pdf_path:
        return ""
    return f"/gradio_api/file={pdf_path}"


def _format_results_html(results: list) -> str:
    if not results:
        return "<p><em>Realiza una búsqueda para ver los artículos recuperados.</em></p>"
    lines = ["<h3>Artículos recuperados</h3>"]
    for i, r in enumerate(results, 1):
        if isinstance(r, dict):
            authors  = ", ".join(r["authors"]) if r["authors"] else "—"
            score    = r["fused_score"]
            title    = r["title"]
            date     = r["issue_date"]
            pdf_path = r.get("pdf_path", "")
        else:
            authors  = ", ".join(r.authors) if r.authors else "—"
            score    = r.fused_score
            title    = r.title
            date     = r.issue_date
            pdf_path = r.pdf_path
        score_str = f"{score:.3f}" if score >= 0.001 else f"{score:.2e}"
        pdf_url   = _pdf_url(pdf_path)
        pdf_link  = f'<a href="{pdf_url}" target="_blank">📄 Abrir {title}</a>' if pdf_url else ""
        lines.append(
            f"<p><strong>[{i}] {title}</strong><br>"
            f"<em>{date} — {authors}</em><br>"
            f"Score: <code>{score_str}</code> {pdf_link}</p>"
        )
    return "\n".join(lines)


def _msg(role, content):
    return {"role": role, "content": content}


def chat(user_message, history, session_results):
    if not user_message.strip():
        yield history, session_results, _format_results_html(session_results)
        return

    available  = _results_to_available(session_results)
    intent     = pipeline.interpret(user_message, available)
    language   = intent.get("language", "en")
    action     = intent.get("action", "none")
    results_md = _format_results_html(session_results)

    if action == "search":
        query      = intent.get("query", user_message)
        results    = pipeline._searcher.search(query)
        results    = pipeline._reranker.rerank(query, results)
        state_results = _results_to_state(results)
        results_md = _format_results_html(state_results)

        history = history + [_msg("user", user_message), _msg("assistant", "")]
        accumulated = ""
        for token in generate_answer(query, results, stream=True, language=language):
            accumulated += token
            history[-1]["content"] = accumulated
            yield history, state_results, results_md

        if not accumulated:
            history[-1]["content"] = generate_answer(query, results, stream=False, language=language)
            yield history, state_results, results_md

    elif action == "summarize":
        article_ids = intent.get("article_ids", [])
        if not article_ids:
            yield history + [_msg("user", user_message),
                _msg("assistant", "No pude identificar el artículo. ¿Puedes especificarlo mejor?")], \
                session_results, results_md
            return
        history = history + [_msg("user", user_message), _msg("assistant", "")]
        accumulated = ""
        for token in pipeline.summarize_article(article_ids[0], stream=True, language=language):
            accumulated += token
            history[-1]["content"] = accumulated
            yield history, session_results, results_md

    elif action == "synthesize":
        article_ids = intent.get("article_ids", [])
        if len(article_ids) < 2:
            yield history + [_msg("user", user_message),
                _msg("assistant", "Para una síntesis necesito al menos dos artículos.")], \
                session_results, results_md
            return
        labels = {
            r["article_id"]: i
            for i, r in enumerate(session_results, 1)
            if r["article_id"] in article_ids
        }
        focus   = intent.get("query", "")
        history = history + [_msg("user", user_message), _msg("assistant", "")]
        accumulated = ""
        for token in pipeline.synthesize(article_ids, query=focus, labels=labels, stream=True, language=language):
            accumulated += token
            history[-1]["content"] = accumulated
            yield history, session_results, results_md

    elif action == "open_pdf":
        article_ids = intent.get("article_ids", [])
        if not article_ids:
            yield history + [_msg("user", user_message),
                _msg("assistant", "No pude identificar el artículo.")], \
                session_results, results_md
            return
        aid      = article_ids[0]
        match = next(
            (r for r in session_results
             if (r["article_id"] if isinstance(r, dict) else r.article_id) == aid),
            None
        )
        pdf_path = (match["pdf_path"] if isinstance(match, dict) else match.pdf_path) if match else None
        title    = (match["title"]    if isinstance(match, dict) else match.title)    if match else aid
        pdf_url  = _pdf_url(pdf_path)
        msg = f'📄 <a href="{pdf_url}" target="_blank">Abrir {title}</a>' if pdf_path and os.path.exists(pdf_path) \
              else f"No encontré el PDF para `{aid}`."
        yield history + [_msg("user", user_message), _msg("assistant", msg)], \
              session_results, results_md

    elif action == "clarify":
        msg = intent.get("response", "¿Puedes aclarar tu petición?")
        yield history + [_msg("user", user_message), _msg("assistant", msg)], \
              session_results, results_md

    else:
        msg = intent.get("response", "No entendí la petición. Prueba con una búsqueda o pide un resumen.")
        yield history + [_msg("user", user_message), _msg("assistant", msg)], \
              session_results, results_md


with gr.Blocks(title="SciAm Knowledge Graph") as demo:
    gr.Markdown(
        "# 🔬 Scientific American Knowledge Graph\n"
        "Corpus 2000–2016 · RAG + Graph Database · Búsqueda semántica cross-lingual"
    )

    session_results = gr.State([])

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Conversación", height=600)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Busca un tema, pide un resumen o una síntesis...",
                    label="", scale=5, container=False, autofocus=True,
                )
                send_btn = gr.Button("Enviar", variant="primary", scale=1)
            clear_btn = gr.Button("Nueva conversación", variant="secondary")

        with gr.Column(scale=2):
            results_panel = gr.HTML(
                value="<p><em>Realiza una búsqueda para ver los artículos recuperados.</em></p>",
                label="Resultados",
            )

    msg_input.submit(
        fn=chat,
        inputs=[msg_input, chatbot, session_results],
        outputs=[chatbot, session_results, results_panel],
    ).then(fn=lambda: "", outputs=msg_input)

    send_btn.click(
        fn=chat,
        inputs=[msg_input, chatbot, session_results],
        outputs=[chatbot, session_results, results_panel],
    ).then(fn=lambda: "", outputs=msg_input)

    clear_btn.click(
        fn=lambda: ([], [], "<p><em>Realiza una búsqueda para ver los artículos recuperados.</em></p>"),
        outputs=[chatbot, session_results, results_panel],
    )


if __name__ == "__main__":
    print(_PDF_BASE)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        allowed_paths=[_PDF_BASE],
    )

