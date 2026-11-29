# Design history

Back to the [README](../README.md).

This project started from two roadmaps written before any code (neither is in this repository): a first one built around Neo4j, ChromaDB and the Claude API (v1), and a second one for a fully open-source local stack (v2). The table compares them with the repository as of 28 November 2026. A reason is given only where one was recorded (README, development notes or the roadmaps themselves); otherwise it says "not recorded".

| Aspect | Initial plan | Now | Reason |
|---|---|---|---|
| Graph database | Neo4j 5.x (v1) | FalkorDB | Not recorded. v2 already lists FalkorDB without a justification |
| LLM | Claude API (v1); Ollama with `qwen2.5:7b` or `gemma2:9b` (v2) | Ollama with Qwen3-30B-A3B-Instruct-2507 (Q4_K_M) | Moving to a local stack: v2 gives zero cost, data that stays local and no rate limits. The change to Qwen3-30B is not recorded |
| Vector database | ChromaDB (v1, v2) | Qdrant | Not recorded. Notes appended at the end of v2 already mention Qdrant |
| Embeddings | `all-mpnet-base-v2` (v1); `all-MiniLM-L6-v2` (v2 body); LaBSE (notes at the end of v2) | `multilingual-e5-base` | LaBSE: the local download was unusable. e5 scored better on general retrieval benchmarks (see [Architecture](architecture.md#models-and-e5-prefixes)). The first two are not recorded |
| Language | English and Spanish | English only (Spanish planned for v2 of the project) | The Spanish articles are mostly translations of the English ones |
| PDF extraction | `pdfplumber` (v1, v2) | Marker plus a parser written for this magazine | Not recorded. Known: Marker's own JSON index proved unreliable, so the parser rebuilds the index from the Markdown (see [Ingestion](ingestion.md)) |
| Chunk size | 500-1000 tokens, overlap 150-200 (v1); 512 with overlap 128 (v2) | about 300 tokens, overlap 100, minimum 60 | Not recorded. 512 is the hard limit of the embedding model |
| Metadata store | none in v1; PostgreSQL 16+ (v2) | PostgreSQL 15 | Not recorded |
| Interface | Streamlit (v1, v2) | Gradio | Not recorded |
| Containers | Ollama in the compose file, `latest` images, ports not restricted, FalkorDB volume at `/data` (v2) | Ollama outside the repository, images pinned by digest, ports bound to `127.0.0.1`, FalkorDB volume at `/var/lib/falkordb/data` | Ports: Qdrant and FalkorDB run without authentication. Volume: with the old target the graph was lost whenever the container was recreated. Ollama and digests: not recorded |
| Python | 3.11+ | 3.14.6 | Not recorded. `marker-pdf` 2.2.0 could not be installed on it without a workaround; 2.2.1, now pinned, installs normally (see [Ingestion](ingestion.md#installing-marker)) |
| Ontology | Designed in Protégé, `sciam.owl` (v2) | Designed in Protégé, `ontology/sciam.rdf`, extended as new topics appeared | The file extension change is not recorded |
| Success metric | Precision@5 above 80% (v1) | 0.73 measured against a target of 0.70 | The change of target is not recorded (see [Testing](testing.md#evaluation)) |
| Corpus | 20-50 issues for an MVP | 1,302 articles, 2000-2016, uneven coverage | Not recorded |
| Schedule | 8 weeks (v1), 9 weeks (v2) | Real duration v1: 4½ weeks (implementation) + ½ week (documentation) = 5 weeks total | Implementation accelerated by using an LLM as a coding assistant; design decisions, evaluation and documentation done by the author |
| Team | Single author | Single author | The project was designed, implemented and documented by one person; an LLM was used as a coding assistant |

## What stayed

The overall shape: PostgreSQL for metadata, a graph database for concepts, a vector database for chunks, a local LLM through Ollama, an ontology designed in Protégé, retrieval-augmented answers with citations, Docker Compose for the databases and Python for everything else.
