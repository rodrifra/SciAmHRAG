# Ingestion

Back to the [README](../README.md). Paths and environment variables are described under [Configuration](../README.md#configuration).

## Ingestion pipeline (optional)

`scripts/process_corpus.sh` turns PDFs into the three stores. It needs your own corpus, laid out as `<SCIAM_PDF_DIR_EN>/<century>/<year>/<stem>.pdf` (for example `.../2000/2015/201501.pdf`).

> **The parsing stage is written for Scientific American only.** `pdf_parser.py` relies on the layout of this magazine: the contents page, the FEATURES and DEPARTMENTS sections, page-number heuristics to tell features from departments, author lines of the form "By X" and the way the Markdown from Marker places the section headings. For any other magazine you would have to analyse its layout and write a parser adapted to it. The cleaner, chunker, databases and query layer do not depend on the magazine.

Open parsing problems (issue 201609, possibly truncated articles, reparsing the earlier corpus) are listed in [Known limitations](../README.md#known-limitations).

```bash
bash scripts/process_corpus.sh 2011          # one year
bash scripts/process_corpus.sh 2011 2012     # a range
CLEAN_MARKER=1 bash scripts/process_corpus.sh 2011   # delete Marker output after parsing
```

Per PDF: Marker converts it to Markdown, then `pdf_parser`, `cleaner` and `chunker` (Postgres and Qdrant). Per year: `concept_extractor`, `enrich_new_classes` and `relation_extractor` (FalkorDB). Marker output is kept in `data/temp` by default, so the parsing can be repeated without running Marker again.

How the stages work:

- `pdf_parser` rebuilds the article index from the Markdown, extracts only the FEATURES articles (the departments are left out) and writes `<year>/<stem>.json`. Marker's own JSON index proved unreliable and is ignored, although the parser still refuses to run if `<stem>_meta.json` is missing from the Marker output. An LLM (through Ollama, `OLLAMA_MODEL_MAIN`) is used only as a fallback when an author name is glued to the first paragraph.

  The index appears in several layouts, because the magazine changed it over the years: numbered headings (`## 28 Title`), bare numbered lines, list items linked to a page anchor, a title followed by `By Author` on the same line, and, since August 2016, bold entries (`**28 Title**`) with the author line (`*By Author*`) right below. Departments also use the bold layout in earlier issues, so a hand-kept list of department names (`_DEPT_TITLES` in `pdf_parser.py`) keeps them out; a new department name has to be added there. Checked on the 203 Markdown files available (old and new Marker output): the bold layout changes the index of `201608` and `201609` and of no other file.

  An article's text is the Markdown from its start to the start of the next article. The last one ends at the first `DEPARTMENTS` heading after it, or at the end of the file if there is none, and a block longer than 120,000 characters is cut there. An index entry whose position cannot be found, or that lands on a position already taken, is dropped with only a warning. To spot dropped entries, compare the log: it prints one `entry:` line per index entry and one `✓` line per article written, so a difference means something was dropped; the `WARNING` lines in between say which.
- `cleaner` asks the LLM to remove captions, biographies, references and advertising. It is told not to alter the article text, but it is an LLM. It also trims the tails the parser leaves: the parser cannot always tell where an article ends (the last article of an issue runs to the first `DEPARTMENTS` heading after it, or to the end of the Markdown, and every block carries the header of the next article). Checked on the seven articles of `201608`: the `raw_text` ended in the next article's header, in a run of model tokens and, for the last article, in a chart legend, while every `clean_text` ended at the last paragraph of its article. If the call to Ollama fails for an article, the cleaner keeps the raw text for it and goes on, so the issue is not stopped and the junk stays in; an empty answer is not treated as a failure, and `clean_text` is then empty. Afterwards it deletes, by pattern, a `[The Author]` block and everything after it. The model runs with a 24,576-token context, so a very long block (the parser allows up to 120,000 characters) can exceed it; Ollama is expected to truncate it, which has not been tested. Without arguments `cleaner.py` processes the years 2010 to 2013, written into the script.
- `chunker` splits articles into chunks of about 300 tokens with 100 tokens of overlap (`CHUNK_SIZE` and `CHUNK_OVERLAP` in `config.py`; 512 is the hard limit of the embedding model), stores them in PostgreSQL and their embeddings in Qdrant. It never updates an article. If the issue is already in the database (matched by year and PDF name), it is left alone and a warning is logged. With `--replace` the chunker first deletes everything stored for that issue, in PostgreSQL and in Qdrant (chunks, sections and author links go with the articles through `ON DELETE CASCADE`; the `authors` table is kept), and then loads it from scratch. Articles are loaded one at a time. If one fails, it is marked `failed` (the error goes to `processing_error`) when its row exists, and the rest of the issue still loads. A later run without `--replace` skips the issue because it exists, so it is fixed with `--replace`. To list what did not load: `SELECT processing_status, count(*) FROM articles GROUP BY 1;` and `SELECT title, processing_error FROM articles WHERE processing_status <> 'completed';` (untested). The graph steps take only `completed` articles: `concept_extractor`, and `relation_extractor` with `--year`. An article's id is built from its year, month and title, so two articles of one issue with the same title would overwrite each other's chunks (not observed). An article with invalid year or month is skipped with a warning. `process_corpus.sh` passes `--replace` only when run with `REPARSE=1`. Other options: `--dry-run` writes `<stem>_chunks.json` and touches no database, `--load-json` loads those files later, and `--year` accepts several years.

Marker is the slow step. On the author's machine one issue (`201601.pdf`, about 80 pages) took 4 minutes. This is a single measurement: the time depends on the number of pages, and `marker_single` starts a new process for every PDF, so the models are loaded again each time. It also logs `Table OCR failed` warnings for some tables (4 of 5 in that issue); the parser does not use tables. The output depends on the Marker version. Running the current parser on the Markdown that an earlier Marker produced reproduces the stored JSON exactly (6 articles for `201601`), so the parser is deterministic for a given Markdown. With `marker-pdf` 2.2.0 and `surya-ocr` 0.23.0 the same issue gives a Markdown 14% larger and 7 articles instead of 6. The versions used for the existing corpus were not recorded, so a new Marker run does not necessarily reproduce it. In that issue the 2.2.0 output also contained degenerate model tokens (`<|im_end|>`) inside an article, which the earlier Markdown did not have, and in `201608` the `raw_text` of one article ends in a long run of numeric tokens (`<|990|><|865|>...`). The cleaner removes them: `clean_text` had none in `201601` or `201608`. A new Marker run should still be checked for them. Only the `.md` and `_meta.json` files are needed afterwards: the images Marker writes can be deleted to save disk space, as the author does. For scale, the cleaner took 4 min 55 s for the seven articles of `201608` (30 to 53 s each) and the chunker about 10 s for `201601`; both are single measurements, so an issue takes about ten minutes from PDF to databases.

`process_corpus.sh` skips Marker when the output folder exists, not when it is complete, so an interrupted run leaves a partial folder that counts as done and the parser then fails. If that happens, delete that issue's folder in `data/temp/<year>/` and run again.

### Parsing and layout variations

The parser (`pdf_parser.py`) is deliberately permissive. It handles several index layouts (numbered headings, bare numbered lines, list items with page anchors, and bold entries since August 2016) and uses fallbacks (page-number heuristics, title search) when the primary pattern fails. This covers the vast majority of the corpus.

However, some issues — especially the earliest ones (2001–2009) and special reports — diverge too much from the expected layout. Rather than adding one-off exceptions to the code, these are treated as **manual exceptions**: the issue is reprocessed, corrected by hand, or accepted as a known gap, and the pipeline logs a warning. The parser is not intended to be universal; for a different magazine, a new parser adapted to its layout would be needed.

**Known examples of layout divergence (treated manually or accepted as gaps):**

- **Issue 201609 (special report):** The heading `# THE **RED** **LINE**` is not recognised, and a looser pattern matches the word *PIPELINE* inside the next article. As a result, *The Red Line* holds the end of *Living to 120*, and *Living to 120* is missing. The cause was reproduced on synthetic text; the fix is pending and affects any issue without page anchors.
- **Early issues (2001–2009):** The index format needed special handling, and some cases were still open at the end of the March 2026 logs. The current state has not been rechecked.
- **Articles with Markdown residue:** 111 of the 1,293 titles held before November 2026 contain `**` or `[` left over from Marker's Markdown. They come from `_clean.json` files generated by an earlier parser; reloading with `REPARSE=1` regenerates them.
- **Possibly truncated articles:** At least one stored article was cut short (*The Coding Revolution*, August 2016). A rough check (articles of three or more pages with fewer than 100 words per page) flags 49 of about 960 articles; it overestimates, because it also flags short articles full of graphics. 103 articles have fewer than 500 words.

**Maintenance note:** The parser's index detection relies on a hand-kept list of department names (`_DEPT_TITLES` in `pdf_parser.py`) to filter out non-article entries. This list has to be kept up to date as new departments appear. Any change to the parser or the cleaner should be followed by a regression check against the Markdown files available (`REPARSE=1`).

---

[Back to the README](../README.md)

### Running one issue by hand

`process_corpus.sh` normally runs all of these stages for you. The commands below run the stages one at a time, to debug an issue or to check that each stage works. This was checked on `201601.pdf` (January 2016) and on `201608.pdf` (August 2016, which uses the newer index layout) with `marker-pdf` 2.2.0: Marker produced the Markdown, the parser found 7 articles in both, and the cleaner produced `clean_text` for all of them. The chunker loaded `201608` with `--replace` (7 articles); run again without the flag on an issue already loaded, it skipped it and left the databases untouched. The commands, from the repository root and with the virtual environment active:

```bash
PDF=<SCIAM_PDF_DIR_EN>/2000/2016/201601.pdf

# 1. Markdown (the slow step)
marker_single "$PDF" --output_dir <SCIAM_DATA_DIR>/temp/2016

# 2. Split into articles: writes processed/2016/201601.json
python3 src/parsers/pdf_parser.py --year 2016 --stem 201601

# 3. Remove captions, biographies, references and ads: writes processed/2016/201601_clean.json
python3 src/parsers/cleaner.py --year 2016 --stem 201601

# 4. Load into PostgreSQL and Qdrant: skips the issue if it is already there,
#    --replace deletes it first and loads it again
python3 src/parsers/chunker.py --year 2016 --stem 201601
```

Pass both `--year` and `--stem` to `cleaner.py` and `chunker.py`: with `--stem` alone they ignore it and process every issue of the default years (2010 to 2013 for the cleaner, `config.YEARS` for the chunker), which for the cleaner is a long run of LLM calls. Steps 2 and 3 need Ollama running, step 2 only for author names that cannot be separated by rules. To try an issue without touching your data, put `SCIAM_DATA_DIR=/tmp/some_dir` in front of each command on the same line (the variables must be on the command line, not set in a different terminal). The fourth stage, `chunker.py`, writes to PostgreSQL and Qdrant, so it cannot be redirected that way.

### Installing Marker

`marker-pdf` is in `requirements.txt`, so `pip install -r requirements.txt` also installs `marker_single`. It is pinned to 2.2.1: version 2.2.0 could not be installed on Python 3.14 without forcing a Pillow version, while 2.2.1 installs with a plain `pip install` and leaves `pip check` clean. The first run downloads its models from Hugging Face, so it needs network access; if your environment sets `HF_HUB_OFFLINE=1`, run that first conversion with `HF_HUB_OFFLINE=0`. Running offline afterwards has not been verified with Marker.

Checked on a clean environment with `201608.pdf`. Marker 2.2.1 produced a Markdown of 265,277 bytes (the 2.2.0 one has 266,178), its contents index has the same 7 entries on the same pages, and `pdf_parser` found the same 7 articles. Four of them have the same word count within 8 words; *Health Check for Humanity* gains 258 words at the end, *The Emptiest Place in Space* loses 53 and *The Secret to Speed* loses 21 and starts differently. The issues already in the corpus were converted with 2.2.0.


## How the knowledge graph was built

The ontology came first. It was designed in Protégé (`ontology/sciam.rdf`, classes under `ScientificConcept`) before any PDF was processed, and then grew as new articles introduced topics the first version did not cover.

- `ontology_config.py` (repository root) builds the class list from the RDF with `owlready2` when it is imported, leaving out `Article` and `Author`, which are in the RDF but are not domain classes. The RDF is the single source of truth for classes, and if it cannot be loaded the import fails with an error.
- `ALIAS_MAP` in the same file is maintained by hand (140 entries when this was written, no repeated keys, 50 target classes): when the LLM returns a class name that does not exist (a warning in the logs), the variant is mapped to the closest canonical class instead of creating a node. Targets are not checked against the class list: an alias pointing at a class that does not exist ends as `ScientificConcept` with the same warning. To list such aliases: `python3 -c "from ontology_config import ONTOLOGY_CLASSES as C, ALIAS_MAP as A; print([(k, v) for k, v in A.items() if v not in C])"` (untested; an empty list is the expected result).
- `concept_extractor` asks the LLM for concepts and assigns each one an ontology class. `enrich_new_classes.py` re-links articles that were already processed after the ontology gained classes; it only adds, it never deletes or edits existing concepts.
- `relation_extractor` looks for pairs of articles that share at least 3 concepts (`--min-shared`) and, by default, have at least one ontology class in common (`--sin-ontology-filter` turns that off). For each pair it gives the LLM the beginning of each article (up to five chunks, but then cut to 3,000 characters, which is roughly the first two or three chunks) and asks for `CONTRADICTS`, `SUPPORTS` or `NEUTRAL` with a confidence. It runs the model with thinking off. Relations with confidence of 0.7 or more (`--confidence`) are stored, in one direction only, and a relation in either direction makes the pair be skipped next time. With `--year` it compares that year's articles against the whole corpus, with `--year` and `--stem` one issue against the corpus, and without arguments every pair. `--dry-run` writes nothing and `--dry-run-log FILE` saves what it would store as a TSV. Neutral pairs are **not** stored, so a second run asks the LLM about them again.
- The seven `RELATES_TO` links between ontology branches (for example `Biochemistry` to `Biology`) are written in `src/db/load_ontology.py`, not in the RDF.

### Extracting concepts, and the manual alias loop

`concept_extractor.py` reads each article's chunks from PostgreSQL, sends up to about 6,000 tokens to the LLM together with the list of ontology classes, and receives concepts (each with a class) and relations between concepts. It then writes to FalkorDB an `Article` node, `ScientificConcept` nodes linked to their `OntologyClass` (`INSTANCE_OF`), and `ABOUT` / `DISCUSSES` / `HAS_PRIMARY_AREA` links from the article. Writes use `MERGE`, and articles already in the graph are skipped.

The LLM does not always return a class that exists. For an unknown name the extractor first looks it up in `ALIAS_MAP`; if that fails it logs `Clase desconocida ... usando ScientificConcept` and stores the concept under the generic class, **losing the class the model proposed**. In the first test year (2016, 16 articles) the model produced 13 different unknown classes, for example `Hydrogeology`, `FoodSafety` and `Cryptography`.

The correction loop is therefore manual: process a year, read the warnings, add each unknown name to `ALIAS_MAP` in `ontology_config.py` (or add a class to the RDF), and run again. Three things to know:

- `ALIAS_MAP` is read when the process starts, so a running extraction does not see new aliases.
- Articles already in the graph are skipped, so a new alias does not reach them.
- `enrich_new_classes.py` does not repair them either: it asks the LLM which classes from a fixed list appear in the text and adds one concept named after each class. It never remaps existing concepts. To apply a new alias to articles already processed, wipe the graph (`load_ontology.py --clean`) and extract again.

`src/db/falkordb.py` cannot be run as a plain script, because Python then imports the file itself instead of the `falkordb` library. To print the graph statistics use `python3 -m src.db.falkordb` from the repository root.

### Running the graph steps

From the repository root, with the virtual environment active:

```bash
python3 src/db/load_ontology.py        # classes and relations; --clean wipes the WHOLE graph first
python3 src/pipeline/concept_extractor.py --year 2016
python3 src/pipeline/relation_extractor.py --year 2016 --dry-run --dry-run-log /tmp/rel_2016.tsv
python3 src/pipeline/relation_extractor.py --year 2016
```

Run one year at a time: parallel runs make Ollama truncate the JSON. Relations go last, once the concepts of the years involved are in the graph. After a large load, run `SAVE` in FalkorDB (see [Architecture](architecture.md#containers)). `concept_extractor.py` also accepts `--article-id` for a single article.

### Behaviour to know about before a full run

Read from the code; none of this has been measured. Authors, neutral pairs and stale data are already listed under [Known limitations](../README.md#known-limitations).

`concept_extractor.py`:
- **Model and request.** It uses the same model as the cleaner (`OLLAMA_MODEL_CLEAN`) with `/no_think` at the start of the prompt, temperature 0 and a 24,576-token context. The prompt lists every allowed class and tells the model to use only those names.
- **Only the start of each article is read.** Chunks are added until their token counts reach 6,000 (the overlap is counted twice), so a long article is read only up to roughly that point.
- **A concept's class is not part of its id.** If two articles produce the same name with different classes, the second write replaces the `ontology_class` property but adds a second `INSTANCE_OF` link and keeps the first. The property shows the last class written, while the links hold all of them, and the ontology filter of `relation_extractor` reads the links.
- **Load the ontology first.** A concept is linked to its `OntologyClass` only if that node already exists. Without `load_ontology.py` the concepts are created with no `INSTANCE_OF` and no error.
- **An article that failed can count as done.** If Ollama itself fails (timeout after 600 s, connection error), nothing is stored and the article is retried next time. If Ollama answers but the JSON is invalid (for example truncated), the extractor logs an error, stores the article with no concepts, counts it as OK and skips it from then on. An empty answer or an empty extraction ends the same way. The request does not use Ollama's JSON mode. To find these articles: `MATCH (a:Article) WHERE NOT (a)-[:ABOUT|DISCUSSES]->() RETURN count(a)` (untested). Deleting such a node makes the extractor process the article again.
- **Concept relations match by exact name.** If the LLM writes a name differently in `concept_relations` than in `concepts`, the relation is dropped, with a message only at debug level.
- **Concept ids come from the name only**: lowercase, every non-alphanumeric character turned into `_`, first 60 characters. Names that differ only in punctuation, or after character 60, become one concept.

`relation_extractor.py`:
- **Pairs can repeat.** The candidate query with the ontology filter has no `DISTINCT` after its second `MATCH`, so a pair can come back once per matching combination of concepts. A neutral pair is not stored, so it can be sent to the LLM more than once in the same run.
- **The verdict rests on the beginnings** of the two articles (about 3,000 characters each), so a confidence of 0.7 says little about the rest of the text.

`load_ontology.py`:
- **Without `--clean` it only adds.** A class removed or renamed in the RDF stays in the graph.
- **A `RELATES_TO` pair with a missing class is silently skipped**, but the script still prints it and counts it as loaded.
- **Classes without a parent.** The last load reported 111 classes and 108 `SUBCLASS_OF` links. Three classes probably have no parent: `ScientificConcept` (the root) and `Article` and `Author`, which are loaded as `OntologyClass` nodes even though the extractor never uses them. The arithmetic fits (111 - 3 = 108) but it has not been checked: `MATCH (c:OntologyClass) WHERE NOT (c)-[:SUBCLASS_OF]->() RETURN c.name` (untested).
