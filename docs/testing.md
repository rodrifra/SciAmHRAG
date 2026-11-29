# Testing and evaluation

Back to the [README](../README.md).

## Tests

`pip install -r requirements.txt` also installs `pytest`. From the repository root:

```bash
python3 -m pytest tests/unit -v
```

In a clean environment built from `requirements.txt`, the 81 unit tests passed in under 3 seconds. They use mocks and need no database, except `test_reranker.py`, which builds the reranker.

`tests/smoke_test.py` and `tests/smoke_test_summary.py` are manual checks against live services and a populated corpus; they reference article IDs that only exist in the author's database. Run them as modules from the repository root, because as plain scripts Python does not find `src`:

```bash
python3 -m tests.smoke_test
```

`smoke_test` was checked this way against a database with a single issue: it loaded the models, connected to the three services and printed the bi-encoder results (the rest of the output was not read). `smoke_test_summary` has not been run as a module.

## Evaluation

Precision@5 over 12 queries in five categories, judged by an LLM (the same Qwen3 model the system uses). Cross-encoder weight 0.2, graph weight 0.4, run on 2026-11-23.

```bash
python3 tests/eval_precision.py --w-cross 0.2 --w-graph 0.4
```

| Category | Queries | P@5 |
|---|---|---|
| simple | 3 | 0.93 |
| temporal | 2 | 0.80 |
| relational | 2 | 0.80 |
| multi_hop | 3 | 0.53 |
| technical | 2 | 0.60 |
| **overall** | **12** | **0.73** |

The target was 0.70. Treat the number with care:

- 12 queries is a small sample, one judgment is worth about 0.02, and the judge shares a model family with the generator.
- `tests/queries_test.py` defines 15 queries. Three (CRISPR, the evolution of AI, neuroscience combined with machine learning) are excluded from the score because they were marked `corpus_covers=False`, on the assumption that the corpus covered 2010-2013. That label has not been rechecked against the full corpus, so the excluded queries may be answerable now.
- It measures **retrieval only**. The quality of the generated answers, summaries and syntheses is not evaluated (see [Known limitations](../README.md#known-limitations)).
- The evaluation passed `--w-cross 0.2 --w-graph 0.4` on the command line. The defaults in `search_crossencoder.py`, which the app uses, are 0.8 / 0.2 / 0.0, so the figure above describes the evaluated weights and not the app's defaults.
- Multi-hop questions are the weak spot. The raw result files are not published because they contain article titles.

## Consistency between PostgreSQL and Qdrant

The chunker writes one point to Qdrant for every chunk it stores in PostgreSQL. This read-only check compares both stores article by article. It needs both services running, and it connects through `config.py`. From the repository root, with the virtual environment active:

```bash
python3 - <<'EOF'
import sys, collections
sys.path.insert(0, '.')
import config, psycopg2
from qdrant_client import QdrantClient
qd = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
cnt = collections.Counter(); off = None
while True:
    pts, off = qd.scroll(config.QDRANT_COLLECTION, limit=2000, offset=off, with_payload=['article_id'], with_vectors=False)
    cnt.update(p.payload.get('article_id') for p in pts)
    if off is None: break
pg = psycopg2.connect(host=config.POSTGRES_HOST, port=config.POSTGRES_PORT, dbname=config.POSTGRES_DB, user=config.POSTGRES_USER, password=config.POSTGRES_PASSWORD)
cur = pg.cursor()
cur.execute("SELECT a.article_id, a.pdf_path, count(c.article_id) FROM articles a LEFT JOIN chunks c ON c.article_id = a.id GROUP BY 1, 2")
ids, diff = set(), []
for aid, pdf, n in cur.fetchall():
    ids.add(aid)
    if cnt.get(aid, 0) != n:
        diff.append((n - cnt.get(aid, 0), n, cnt.get(aid, 0), aid[:50], pdf.split('/')[-1]))
print('points', sum(cnt.values()), '| articles with a difference:', len(diff))
for d in sorted(diff, reverse=True)[:12]: print(d)
print('points whose article_id is not in PostgreSQL:', sum(v for k, v in cnt.items() if k not in ids))
EOF
```

Each tuple is: chunks in PostgreSQL minus points in Qdrant, chunks in PostgreSQL, points in Qdrant, article id, PDF. On a consistent corpus it prints `articles with a difference: 0` and no tuples. On 29 November 2026 it printed 3 articles, 92 chunks in total without points, and no points without an article; they are listed under [Known limitations](../README.md#known-limitations).
