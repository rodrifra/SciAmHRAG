# Architecture

Back to the [README](../README.md).

## Search score

How the score is built (`src/query/search_crossencoder.py`): Qdrant returns candidate chunks (4 × `top_k`, deduplicated by article); the cross-encoder scores each candidate; FalkorDB contributes the share of the query's concepts that appear among the article's concepts; PostgreSQL supplies the metadata. The fused score is `w_cross · cross-encoder + w_graph · concept overlap + w_qdrant · bi-encoder`. The default weights are 0.8 / 0.2 / 0.0, but when the cross-encoder scores of the candidates span less than 0.1 ("collapse", see [Known limitations](../README.md#known-limitations)) it switches to 0.3 / 0.3 / 0.4. A small reranker (`reranker.py`) then multiplies the score by up to +10% for a year mentioned in the query, +10% for concept coverage and +15% for title overlap. Related articles found in the graph are attached to each result but do not affect its score.

## Models and e5 prefixes

The models and their roles are listed in the [README](../README.md#stack).

`multilingual-e5-base` replaced LaBSE early on: the local LaBSE download was unusable, and e5 scored better on general retrieval benchmarks. The project began as bilingual (English and Spanish), but the Spanish articles are mostly translations of the English ones, so cross-lingual alignment stopped mattering and retrieval quality took priority. For historical reasons the config variable is still called `LABSE_MODEL_PATH`.

Queries are encoded with the `query: ` prefix that e5 models expect (`search.py`, `search_crossencoder.py`), but chunks are encoded without the `passage: ` prefix (`chunker.py`). The asymmetry is known; its effect on retrieval has not been measured, and fixing it means re-embedding the whole Qdrant collection.

## Containers

`docker-compose.yml` starts three databases. Images are pinned by digest and every port is bound to `127.0.0.1`, because Qdrant and FalkorDB run without authentication.

| Container | Purpose |
|---|---|
| `sciam_postgres` | Metadata and chunk text. The schema in `src/db/schema_postgres.sql` is applied on the first start, when the data directory is empty. |
| `sciam_vector_db` | Embeddings for semantic search |
| `sciam_graph_db` | Concept graph built from an ontology |

Ollama is an external prerequisite, reachable at `SCIAM_OLLAMA_HOST` (default `http://localhost:11434`).

FalkorDB writes its dump to `/var/lib/falkordb/data` inside the container, so the compose file mounts the volume there and not at `/data`. With the wrong target the graph looked persistent but was lost whenever the container was recreated. Checked: `SAVE` writes `dump.rdb` into `infra_data/falkor`, and the nodes survive a restart. Redis saves on a schedule only, so after a large load run `docker exec sciam_graph_db redis-cli SAVE` before stopping anything.

> **TODO:** the schema auto-apply has not been tested on a clean PostgreSQL volume.
