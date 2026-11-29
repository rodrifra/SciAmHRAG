"""
src/db/falkordb.py
Operaciones sobre el grafo sciam_graph en FalkorDB.

Una advertencia: FalkorDB no soporta MERGE con propiedades en el patrón de relación (como sí hace Neo4j). Si al probar link_contradicts da error, hay que separarlo en MATCH + MERGE sin props + SET. Te lo digo ya para que no te pille de sorpresa.
"""

import logging
from typing import Optional

from falkordb import FalkorDB

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import FALKOR_HOST, FALKOR_PORT, FALKOR_GRAPH

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client singleton
# ---------------------------------------------------------------------------

_db: Optional[FalkorDB] = None
_graph = None


def get_graph():
    global _db, _graph
    if _graph is None:
        _db = FalkorDB(host=FALKOR_HOST, port=FALKOR_PORT)
        _graph = _db.select_graph(FALKOR_GRAPH)
        log.info("FalkorDB conectado (%s:%s) grafo=%s", FALKOR_HOST, FALKOR_PORT, FALKOR_GRAPH)
    return _graph


def close_client() -> None:
    global _db, _graph
    _db = None
    _graph = None
    log.info("FalkorDB client cerrado")


# ---------------------------------------------------------------------------
# Article nodes
# ---------------------------------------------------------------------------

def upsert_article(article_id: str, title: str, language: str, issue_date: str) -> None:
    """
    issue_date: string ISO 'YYYY-MM-DD'
    MERGE por article_id para idempotencia.
    """
    q = """
        MERGE (a:Article {article_id: $article_id})
        SET a.title = $title,
            a.language = $language,
            a.issue_date = $issue_date
    """
    get_graph().query(q, {
        'article_id': article_id,
        'title': title,
        'language': language,
        'issue_date': issue_date,
    })


# ---------------------------------------------------------------------------
# Author nodes
# ---------------------------------------------------------------------------

def upsert_author(author_id: str, name: str) -> None:
    q = """
        MERGE (a:Author {author_id: $author_id})
        SET a.name = $name
    """
    get_graph().query(q, {'author_id': author_id, 'name': name})


def link_written_by(article_id: str, author_id: str) -> None:
    q = """
        MATCH (a:Article {article_id: $article_id})
        MATCH (au:Author {author_id: $author_id})
        MERGE (a)-[:WRITTEN_BY]->(au)
    """
    get_graph().query(q, {'article_id': article_id, 'author_id': author_id})


# ---------------------------------------------------------------------------
# ScientificConcept nodes
# ---------------------------------------------------------------------------

def upsert_concept(concept_id: str, name: str, ontology_class: str) -> None:
    """
    ontology_class: nombre de la OntologyClass (e.g. 'Neuroscience')
    Crea el concepto y lo vincula a su OntologyClass.
    """
    q = """
        MERGE (c:ScientificConcept {concept_id: $concept_id})
        SET c.name = $name,
            c.ontology_class = $ontology_class
    """
    get_graph().query(q, {
        'concept_id': concept_id,
        'name': name,
        'ontology_class': ontology_class,
    })
    # Vincula a OntologyClass si existe
    q2 = """
        MATCH (c:ScientificConcept {concept_id: $concept_id})
        MATCH (oc:OntologyClass {name: $ontology_class})
        MERGE (c)-[:INSTANCE_OF]->(oc)
    """
    get_graph().query(q2, {'concept_id': concept_id, 'ontology_class': ontology_class})


# ---------------------------------------------------------------------------
# Article → Concept relations
# ---------------------------------------------------------------------------

def link_about(article_id: str, concept_id: str) -> None:
    _link_article_concept(article_id, concept_id, 'ABOUT')


def link_discusses(article_id: str, concept_id: str) -> None:
    _link_article_concept(article_id, concept_id, 'DISCUSSES')


def link_primary_area(article_id: str, concept_id: str) -> None:
    _link_article_concept(article_id, concept_id, 'HAS_PRIMARY_AREA')


def _link_article_concept(article_id: str, concept_id: str, rel_type: str) -> None:
    q = f"""
        MATCH (a:Article {{article_id: $article_id}})
        MATCH (c:ScientificConcept {{concept_id: $concept_id}})
        MERGE (a)-[:{rel_type}]->(c)
    """
    get_graph().query(q, {'article_id': article_id, 'concept_id': concept_id})


# ---------------------------------------------------------------------------
# Article → Article relations
# ---------------------------------------------------------------------------

def link_contradicts(article_id: str, target_id: str, confidence: float) -> None:
    _link_article_article(article_id, target_id, 'CONTRADICTS', confidence)


def link_supports(article_id: str, target_id: str, confidence: float) -> None:
    _link_article_article(article_id, target_id, 'SUPPORTS', confidence)


def link_translation_of(article_id: str, target_id: str) -> None:
    q = """
        MATCH (a:Article {article_id: $article_id})
        MATCH (b:Article {article_id: $target_id})
        MERGE (a)-[:TRANSLATION_OF]->(b)
    """
    get_graph().query(q, {'article_id': article_id, 'target_id': target_id})


def _link_article_article(article_id: str, target_id: str, rel_type: str, confidence: float) -> None:
    q = f"""
        MATCH (a:Article {{article_id: $article_id}})
        MATCH (b:Article {{article_id: $target_id}})
        MERGE (a)-[r:{rel_type}]->(b)
        SET r.confidence = $confidence
    """
    get_graph().query(q, {
        'article_id': article_id,
        'target_id': target_id,
        'confidence': confidence,
    })


# ---------------------------------------------------------------------------
# Concept → Concept relations
# ---------------------------------------------------------------------------

def link_relates_to(concept_id: str, target_id: str) -> None:
    _link_concept_concept(concept_id, target_id, 'RELATES_TO')


def link_subtopic_of(concept_id: str, target_id: str) -> None:
    _link_concept_concept(concept_id, target_id, 'SUBTOPIC_OF')


def _link_concept_concept(concept_id: str, target_id: str, rel_type: str) -> None:
    q = f"""
        MATCH (a:ScientificConcept {{concept_id: $concept_id}})
        MATCH (b:ScientificConcept {{concept_id: $target_id}})
        MERGE (a)-[:{rel_type}]->(b)
    """
    get_graph().query(q, {'concept_id': concept_id, 'target_id': target_id})


# ---------------------------------------------------------------------------
# Queries de lectura (útiles en query layer, Fase 5)
# ---------------------------------------------------------------------------

def get_concepts_for_article(article_id: str) -> list:
    """Retorna todos los conceptos vinculados a un artículo (ABOUT + DISCUSSES + HAS_PRIMARY_AREA)."""
    q = """
        MATCH (a:Article {article_id: $article_id})-[r:ABOUT|DISCUSSES|HAS_PRIMARY_AREA]->(c:ScientificConcept)
        RETURN type(r) AS rel, c.concept_id AS concept_id, c.name AS name, c.ontology_class AS ontology_class
    """
    result = get_graph().query(q, {'article_id': article_id})
    return [{'rel': r[0], 'concept_id': r[1], 'name': r[2], 'ontology_class': r[3]}
            for r in result.result_set]


def get_articles_for_concept(concept_id: str) -> list:
    """Artículos que tratan un concepto dado."""
    q = """
        MATCH (a:Article)-[:ABOUT|DISCUSSES|HAS_PRIMARY_AREA]->(c:ScientificConcept {concept_id: $concept_id})
        RETURN a.article_id AS article_id, a.title AS title, a.issue_date AS issue_date
    """
    result = get_graph().query(q, {'concept_id': concept_id})
    return [{'article_id': r[0], 'title': r[1], 'issue_date': r[2]}
            for r in result.result_set]


def get_related_articles(article_id: str) -> list:
    """Artículos relacionados vía conceptos compartidos (2 saltos)."""
    q = """
        MATCH (a:Article {article_id: $article_id})-[:ABOUT|DISCUSSES]->(c:ScientificConcept)
              <-[:ABOUT|DISCUSSES]-(b:Article)
        WHERE b.article_id <> $article_id
        RETURN b.article_id AS article_id, b.title AS title, count(c) AS shared_concepts
        ORDER BY shared_concepts DESC
        LIMIT 10
    """
    result = get_graph().query(q, {'article_id': article_id})
    return [{'article_id': r[0], 'title': r[1], 'shared_concepts': r[2]}
            for r in result.result_set]


# ---------------------------------------------------------------------------
# Stats / health
# ---------------------------------------------------------------------------

def graph_stats() -> dict:
    q = "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count"
    result = get_graph().query(q)
    nodes = {r[0]: r[1] for r in result.result_set}

    q2 = "MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS count"
    result2 = get_graph().query(q2)
    rels = {r[0]: r[1] for r in result2.result_set}

    return {'nodes': nodes, 'relations': rels}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import json
    print(json.dumps(graph_stats(), indent=2))
    close_client()

