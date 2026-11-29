#!/usr/bin/env python3
"""
Carga la ontología sciam.rdf en FalkorDB.
Crea nodos para cada clase y relaciones subClassOf entre ellas.
"""

import sys
from pathlib import Path

# Fix shadowing: src/db/falkordb.py tiene el mismo nombre que la librería.
_project_root = str(Path(__file__).resolve().parents[2])
sys.path = [p for p in sys.path if not p.endswith("src/db")]
sys.path.insert(0, _project_root)

from owlready2 import get_ontology
from falkordb import FalkorDB

ONTOLOGY_PATH = str(Path(_project_root) / "ontology" / "sciam.rdf")
FALKOR_HOST = "localhost"
FALKOR_PORT = 6379
GRAPH_NAME = "sciam_graph"


def load_ontology(path: str):
    print(f"Cargando ontología desde {path}...")
    onto = get_ontology(f"file://{path}").load()
    print(f"Ontología cargada: {onto.base_iri}")
    return onto


def connect_falkordb(host: str, port: int):
    print(f"Conectando a FalkorDB en {host}:{port}...")
    client = FalkorDB(host=host, port=port)
    graph = client.select_graph(GRAPH_NAME)
    print(f"Grafo seleccionado: {GRAPH_NAME}")
    return graph


def clear_graph(graph):
    print("Limpiando grafo existente...")
    graph.query("MATCH (n) DETACH DELETE n")
    print("Grafo limpio.")


def get_local_name(entity) -> str:
    """Extrae el nombre local de una entidad OWL."""
    return entity.name


def load_classes(graph, onto):
    """Crea un nodo OntologyClass por cada clase de la ontología."""
    print("\nCargando clases...")
    classes = list(onto.classes())
    for cls in classes:
        name = get_local_name(cls)
        graph.query(
            "MERGE (c:OntologyClass {name: $name})",
            {"name": name}
        )
        print(f"  Clase: {name}")
    print(f"Total clases cargadas: {len(classes)}")
    return classes


def load_subclass_relations(graph, onto):
    """Crea relaciones SUBCLASS_OF entre clases."""
    print("\nCargando relaciones subClassOf...")
    count = 0
    for cls in onto.classes():
        child = get_local_name(cls)
        for parent in cls.is_a:
            # is_a puede contener restricciones además de clases, filtramos
            if hasattr(parent, 'name') and parent.name != 'Thing':
                parent_name = get_local_name(parent)
                graph.query(
                    """
                    MATCH (child:OntologyClass {name: $child})
                    MATCH (parent:OntologyClass {name: $parent})
                    MERGE (child)-[:SUBCLASS_OF]->(parent)
                    """,
                    {"child": child, "parent": parent_name}
                )
                print(f"  {child} -> SUBCLASS_OF -> {parent_name}")
                count += 1
    print(f"Total relaciones cargadas: {count}")


def load_relates_to(graph):
    """
    Crea relaciones RELATES_TO entre clases que cruzan ramas semánticas.
    Estas clases tienen un único padre en la jerarquía pero están relacionadas
    con clases de otras ramas — se resuelve con RELATES_TO en lugar de
    múltiples subClassOf para mantener la jerarquía limpia.
    """
    print("\nCargando relaciones RELATES_TO entre ramas...")
    cross_relations = [
        # Bioquímica: está bajo Chemistry, se relaciona con Biology
        ("Biochemistry",           "Biology"),
        # Bioingeniería: está bajo Engineering, se relaciona con Biology
        ("Bioengineering",         "Biology"),
        # Ingeniería Biomédica: está bajo Engineering, se relaciona con Medicine
        ("BiomedicalEngineering",  "Medicine"),
        # Ingeniería Ambiental: está bajo EarthEnvironmentalScience, se relaciona con Engineering
        ("EnvironmentalEngineering", "Engineering"),
        # Astroquímica: está bajo Chemistry, se relaciona con AstrophysicsCosmology
        ("Astrochemistry",         "AstrophysicsCosmology"),
        # Ciencia Atmosférica (Tierra) se relaciona con Física Atmosférica (Physics)
        ("AtmosphericScience",     "AtmosphericPhysics"),
        # Biología Marina: está bajo EcologyZoology, se relaciona con Biology
        ("MarineBiology",          "Biology"),
    ]
    count = 0
    for source, target in cross_relations:
        graph.query(
            """
            MATCH (a:OntologyClass {name: $source})
            MATCH (b:OntologyClass {name: $target})
            MERGE (a)-[:RELATES_TO]->(b)
            """,
            {"source": source, "target": target}
        )
        print(f"  {source} -> RELATES_TO -> {target}")
        count += 1
    print(f"Total relaciones RELATES_TO cargadas: {count}")


def verify(graph):
    """Verifica el estado del grafo tras la carga."""
    print("\nVerificando grafo...")

    result = graph.query("MATCH (c:OntologyClass) RETURN count(c) AS total")
    print(f"  Nodos OntologyClass: {result.result_set[0][0]}")

    result = graph.query("MATCH ()-[r:SUBCLASS_OF]->() RETURN count(r) AS total")
    print(f"  Relaciones SUBCLASS_OF: {result.result_set[0][0]}")

    result = graph.query("MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS total")
    print(f"  Relaciones RELATES_TO:  {result.result_set[0][0]}")

    print("\n  Jerarquía raíz (hijos directos de ScientificConcept):")
    result = graph.query(
        """
        MATCH (child:OntologyClass)-[:SUBCLASS_OF]->(parent:OntologyClass {name: 'ScientificConcept'})
        RETURN child.name ORDER BY child.name
        """
    )
    for row in result.result_set:
        print(f"    - {row[0]}")


def main():
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--clean", action="store_true",
                     help="Borra el grafo antes de cargar (por defecto: NO borra)")
    args = cli.parse_args()

    try:
        onto = load_ontology(ONTOLOGY_PATH)
        graph = connect_falkordb(FALKOR_HOST, FALKOR_PORT)
        if args.clean:
            clear_graph(graph)
        else:
            print("Modo incremental — grafo existente conservado (usa --clean para borrar).")
        load_classes(graph, onto)
        load_subclass_relations(graph, onto)
        load_relates_to(graph)
        verify(graph)
        print("\nCarga completada con éxito.")
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
