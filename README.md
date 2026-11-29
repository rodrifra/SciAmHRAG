# SciAmHRAG

Hybrid RAG over a personal archive of scientific magazine articles: vector search, a knowledge graph and a local LLM, with conversational search, summaries and syntheses.

> **Not affiliated with Scientific American.** This is an independent personal project. It is not affiliated with, endorsed by or sponsored by Scientific American or its publisher, and the name is a trademark of its owner. **No magazine content is distributed in this repository**: no PDFs, no extracted text, no covers. You need your own copy of the corpus to run the ingestion pipeline.

**Status:** v1, English corpus only (2000-2016). A Spanish edition with cross-lingual retrieval is planned for v2.

The corpus in PostgreSQL has 1,302 articles (28 November 2026). Coverage is uneven: 2000 has 12 articles and 2001 has 43, 2016 stops at August apart from a September issue that is loaded incompletely, and every other year has between 65 and 145, so the earliest issues are incomplete (see [Known limitations](#known-limitations)).

## What it does

You ask in natural language and the system works out what you want:

- **Search**: finds relevant articles and answers with citations to the retrieved articles, streamed token by token.
- **Summarize** or **synthesize** one or several of the articles already retrieved in the conversation.
- **Open the PDF** of a retrieved article. The link in the results panel was checked with one article (see [PDF links](#pdf-links)); the `open_pdf` action of the chat has not been tested.

```mermaid
flowchart LR
    Q[User message] --> I[Intent interpretation<br/>local LLM]
    I -->|search| S[Hybrid search<br/>Qdrant + FalkorDB + Postgres]
    S --> R[Cross-encoder rerank]
    R --> G[Answer with citations<br/>local LLM, streamed]
    I -->|summarize / synthesize / open PDF| A[Article-level actions]
```

How the score is built (Qdrant candidates, cross-encoder, graph overlap, reranker): see [docs/architecture.md](docs/architecture.md#search-score).

## Demo

Two screenshots of the Gradio app: a search, then a follow-up that refers to the results by number. The interface is in Spanish; the questions and answers shown are in English.

![Search for articles on quantum black holes: five retrieved articles with score and PDF link, and an answer with citations](docs/images/find.png)

![The follow-up "compare article 1 an 4", typo included, compares the first and fourth results](docs/images/compare-1.png)

These are examples, not an evaluation: retrieval quality is measured in [docs/testing.md](docs/testing.md#evaluation). The full comparison answer, in five screenshots, is in [docs/demo.md](docs/demo.md).

## Stack

| Component | Role |
|---|---|
| PostgreSQL 15 | Structured metadata: articles, authors, sections, chunks |
| Qdrant | Vector store: one embedding per chunk (collection `sciam_chunks`, 768 dimensions) |
| FalkorDB | Knowledge graph: ontology classes, concepts and their relations |
| Ollama | Local LLM inference (runs outside this repository) |
| Gradio | Web interface |

Models: `multilingual-e5-base` for embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking, and Qwen3-30B-A3B-Instruct-2507 (Q4_K_M) as the LLM.

Details on models, the e5 prefixes, the containers and the score fusion are in [docs/architecture.md](docs/architecture.md).

## Requirements

Developed and tested on Debian Linux with Python 3.14.6, an NVIDIA driver 595 (CUDA 13.2) and a laptop RTX 5090 with 24 GB of VRAM.

- `requirements.txt` pins torch 2.15.0. Blackwell GPUs need a CUDA 12.8+ build and a recent driver.
- The LLM weighs about 18 GB. On a 24 GB GPU the context is capped at 24576 tokens (see `Modelfile`); with less VRAM, use a smaller model and change `OLLAMA_MODEL_*` in `config.py`.
- Docker with the Compose plugin, and Ollama.

## Setup

```bash
git clone git@github.com:rodrifra/SciAmHRAG.git && cd SciAmHRAG
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then edit it, see Configuration
docker compose up -d
```

1. **Embedding and reranking models.** `config.py` loads them from disk only (no downloads at run time). Place them in `SCIAM_MODELS_DIR` as `mE5-base` (`intfloat/multilingual-e5-base`) and `ms-marco-MiniLM-L-6-v2` (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
   Download them once, on a machine with network access. If your environment sets `HF_HUB_OFFLINE=1`, the command overrides it for this one run. It excludes the ONNX and OpenVINO copies, which the project does not use:
   ```bash
   M=/absolute/path/to/your/SCIAM_MODELS_DIR
   HF_HUB_OFFLINE=0 python3 - "$M" <<'EOF'
   import sys
   from huggingface_hub import snapshot_download
   skip = ['onnx/*', 'openvino/*', 'pytorch_model.bin', '*.h5', 'tf_model*', '*.ot']
   for repo, name in [('intfloat/multilingual-e5-base', 'mE5-base'), ('cross-encoder/ms-marco-MiniLM-L-6-v2', 'ms-marco-MiniLM-L-6-v2')]:
       snapshot_download(repo, local_dir=f'{sys.argv[1]}/{name}', ignore_patterns=skip)
   EOF
   ```
   Checked on a clean environment: about 2 minutes on the author's connection, 1.1 GB for `mE5-base` and 175 MB for the reranker, and both load from disk with `HF_HUB_OFFLINE=1`.
2. **LLM.** Download any Q4_K_M GGUF of Qwen3-30B-A3B-Instruct-2507, put it next to the `Modelfile`, and run `ollama create qwen3_30b_q4_k_m -f Modelfile`. The model name must match `config.py`.
3. **Empty databases (fresh install only).** Create the vector collection and load the ontology:
   ```bash
   python3 src/db/init_qdrant.py      # creates sciam_chunks
   python3 src/db/load_ontology.py    # loads ontology/sciam.rdf into FalkorDB
   ```
   > **Warning:** `init_qdrant.py` **deletes the collection if it already exists**, and with it every stored vector. Never run it against a populated database. `load_ontology.py` is incremental (`MERGE`) and only wipes the graph with `--clean`.
4. **Corpus.** Without it the databases are empty: the app starts, but there is nothing to search. See [Ingestion pipeline](docs/ingestion.md#ingestion-pipeline-optional).
5. **Run the app:** `python3 app.py`, then open http://127.0.0.1:7860.

## Configuration

Settings live in `config.py`. Secrets and machine-specific paths come from environment variables, loaded from `.env` (git-ignored, template in `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_PASSWORD` | none, required | Database password |
| `POSTGRES_HOST` / `PORT` / `DB` / `USER` | `localhost` / `5432` / `sciam_db` / `postgres` | Connection settings |
| `INFRA_DATA_DIR` | `./infra_data` | Where the database volumes live (used by Compose) |
| `SCIAM_DATA_DIR` | `./data` | Derived data (`processed/`, `temp/`) |
| `SCIAM_PDF_DIR_EN` / `SCIAM_PDF_DIR_ES` | `<data>/pdf/en` / `<data>/pdf/es` | Your PDFs |
| `SCIAM_MODELS_DIR` | `./models` | Embedding and reranking models |
| `SCIAM_LOGS_DIR` | `./logs` | Pipeline logs |
| `SCIAM_OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint, with protocol |

Qdrant and FalkorDB host, port and names are defined in `config.py`, and repeated by hand in `src/db/init_qdrant.py` and `src/db/load_ontology.py`. If you change them, change all three.

Two details that cost time:

- `POSTGRES_PASSWORD` is only applied when the database volume is created. For an existing database, change it with `ALTER USER`.
- Relative paths in `.env` are resolved against the **current directory**, not against the repository. Use absolute paths, or always launch from the repository root.

### PDF links

The web app serves the PDFs through Gradio, which only serves files under `SCIAM_PDF_DIR_EN` (`app.py` registers it in `allowed_paths`). The expected layout is `<SCIAM_PDF_DIR_EN>/<century>/<year>/<stem>.pdf`. If you keep the PDFs elsewhere and link them (for example `data/pdf/en/2000` pointing to another directory), note that in testing a PDF reached through a symbolic link inside that directory was refused (`File not allowed`) until `SCIAM_PDF_DIR_EN` pointed at the real directory. The Gradio version was not recorded, so the exact cause is not confirmed. The simplest setup is to put the PDFs, or a link whose target is `SCIAM_PDF_DIR_EN` itself, in that tree.

The path stored in PostgreSQL (`articles.pdf_path`) is the absolute path of the PDF when the issue was ingested, so moving the PDFs or the repository afterwards breaks the links until the issues are ingested again. Checked on the author's machine with one article.

## Documentation

- [Architecture](docs/architecture.md): search score, models and e5 prefixes, containers.
- [Ingestion](docs/ingestion.md): PDF to databases pipeline, running one issue by hand, Marker, knowledge graph construction.
- [Demo](docs/demo.md): screenshots of a search and of a follow-up comparison.
- [Testing and evaluation](docs/testing.md): unit and smoke tests, Precision@5 evaluation.
- [Design history](docs/history.md): what the initial roadmaps planned and what the project became.

## Project structure

```
app.py                 Gradio interface
config.py              Central configuration
ontology_config.py     Ontology classes (read from the RDF) and manual alias map
docker-compose.yml     PostgreSQL, Qdrant, FalkorDB
Modelfile              Ollama model definition (weights not included)
ontology/              sciam.rdf, the ontology designed in Protégé
scripts/               process_corpus.sh
src/
├── db/                Database clients, PostgreSQL schema, Qdrant and ontology loaders
├── llm/               Ollama client and prompts
├── parsers/           PDF parser, cleaner, chunker
├── pipeline/          Concept and relation extraction
└── query/             Search, reranking and RAG
tests/                 Unit tests, smoke tests and the retrieval evaluation
docs/                  Architecture, ingestion and testing documentation
```

## Known limitations

- **English corpus only** in v1. Cross-lingual retrieval is deferred to v2.
- **The pipeline cannot be reproduced end to end** without your own PDFs.
- **Generation is not evaluated.** In manual testing, summaries and syntheses ignored requested length limits, added knowledge that was not in the articles, and invented contradictions between articles that cover different cases. The 0.73 in [docs/testing.md](docs/testing.md#evaluation) says nothing about this.
- **Cross-encoder behaviour.** `ms-marco-MiniLM` collapses on relational and temporal queries (its scores drop close to zero and stop discriminating). The fusion weights (cross-encoder 0.2, graph 0.4) were tuned to limit the damage. It also produces lexical false positives on medical queries: an article on malaria ranked first for "vaccine development" with a cross-encoder score of 0.975. Weights alone do not fix this.
- **Parsing and layout variations.** The parser is deliberately permissive: it handles several index layouts and uses fallbacks when the primary pattern fails. Some issues (especially early ones and special reports) diverge too much to be handled automatically. Rather than adding one-off exceptions to the code, these are treated as **manual exceptions** or accepted as known gaps. The parser is not intended to be universal; for a different magazine, a new parser adapted to its layout would be needed (see [Ingestion](docs/ingestion.md#parsing-and-layout-variations)). Known examples and maintenance notes are documented in [Ingestion](docs/ingestion.md#parsing-and-layout-variations).
- **Absolute PDF paths.** `articles.pdf_path` holds the absolute path of the PDF (see [PDF links](#pdf-links)), although the comment in `src/db/schema_postgres.sql` describes it as a path relative to the project root.
- **Relations between articles.** `CONTRADICTS` and `SUPPORTS` are classified by an LLM from the first five chunks of each article, truncated, so they are a rough signal.
- **Ollama.** With the MoE model, two simultaneous requests truncated the JSON output (the KV cache takes a fixed 4.3 GB). Run one request at a time.
- **Hard-coded defaults.** The batch default of `cleaner.py`, the year hints in the reranker and several comments still assume a 2010-2013 corpus.
  `reranker.py` only recognises years from 2010 to 2013 in a query (`CORPUS_YEAR_MIN/MAX`), so a query that mentions 2005 or 2015 gets no recency boost. `YEARS` in `config.py` is also 2010-2013; it is the default of `cleaner.py` and `chunker.py` when run without `--year`, but `process_corpus.sh` always passes the year.
- **Author identifiers.**
  > **TODO (decision pending):** `concept_extractor.py` builds author IDs with the regex `[^w]` (a missing backslash), so it replaces every character except the letter "w", and authors whose names have the same length collapse into one node. Nothing in the query layer reads `Author` nodes, and authors are stored in PostgreSQL (`authors`, `article_authors`). Decide whether to fix the regex or remove authors from the graph.
- **Unknown concept classes.** Classes the LLM invents and `ALIAS_MAP` does not cover are stored as `ScientificConcept`, and the original class is lost. See [Extracting concepts, and the manual alias loop](docs/ingestion.md#extracting-concepts-and-the-manual-alias-loop).
- **Neutral article pairs are not stored**, so every run of `relation_extractor` repeats the LLM calls for them.
- **Incomplete early issues.** Years 2000 and 2001 have 12 and 43 articles, and some months have a single one. The cause has not been investigated.
- **Three articles have no vectors in Qdrant.** `sciam_2015_07_mystery_of_the_hidden_cosmos` (issue 201507) and `sciam_2015_10_trouble_in_mind` and `sciam_2015_10_more_evidence_less_poverty` (issue 201510) have 44, 28 and 20 chunks in PostgreSQL and no points in Qdrant, so they cannot appear in a semantic search (36,122 chunks against 36,030 points on 29 November 2026). Found by comparing both stores article by article: every other article matches and no point lacks its article. The cause is not known. The current chunker marks an article `completed` only after inserting its points, so an earlier version of the chunker is a guess. The fix is pending: compute their embeddings again. The check is in [docs/testing.md](docs/testing.md#consistency-between-postgresql-and-qdrant).
- **Passage prefix.** Chunks are embedded without the `passage: ` prefix (see [Models and e5 prefixes](docs/architecture.md#models-and-e5-prefixes)); the effect is unmeasured.
- **Nothing detects stale data.** The pipeline decides what to skip by whether the output already exists (`<stem>.json`, `<stem>_clean.json`, an `Article` node in FalkorDB), not by whether it is up to date. After a change to the parser or the cleaner, run the issue again with `REPARSE=1`. `concept_extractor` never updates an article that is already in the graph, so the graph has to be wiped to pick up changes.
- **Qdrant client and server versions.** With `qdrant-client` 1.20.0 installed and the server image at 1.16.3 (the digest pinned in `docker-compose.yml`), the client warns that the versions are incompatible: it expects the same major version and a minor difference of at most one. A count query worked, but the effect on inserts and searches has not been checked. `requirements.txt` pins `qdrant-client==1.16.2`, the server's series, and with it the warning does not appear. Updating the server cannot skip minor versions on a single node (1.16 to 1.20 means going through 1.17, 1.18 and 1.19, each at its latest patch), and the data volume is kept between steps.
- **Python 3.14 is recent.** `marker-pdf` 2.2.0 could not be installed on it without forcing a Pillow version, which is why `requirements.txt` pins 2.2.1: it installs with a plain `pip install` and leaves `pip check` clean.

## License

Code: GPL-3.0, see `LICENSE`. The license covers this code only, not the corpus or any magazine content. Third-party tools and model weights (Marker, surya-ocr, Qwen, e5, MiniLM) are subject to their own licenses.
