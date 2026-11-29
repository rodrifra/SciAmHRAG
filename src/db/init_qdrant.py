#!/usr/bin/env python3
"""
Inicializa la colección Qdrant para sciam_chunks.
Crea la colección con configuración mE5-base (768 dims, Cosine)
y define índices sobre los payload fields para filtrado eficiente.
"""

import sys
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PayloadSchemaType,
)

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "sciam_chunks"
VECTOR_SIZE = 768  # mE5-base


def connect(host: str, port: int) -> QdrantClient:
    print(f"Conectando a Qdrant en {host}:{port}...")
    client = QdrantClient(host=host, port=port)
    print("Conexión establecida.")
    return client


def create_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME in existing:
        print(f"Colección '{COLLECTION_NAME}' ya existe. Eliminando...")
        client.delete_collection(COLLECTION_NAME)

    print(f"Creando colección '{COLLECTION_NAME}'...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,
        ),
    )
    print(f"Colección creada: {VECTOR_SIZE} dims, métrica Cosine.")


def create_payload_indexes(client: QdrantClient):
    """Índices sobre payload para filtrado eficiente sin búsqueda vectorial."""
    print("\nCreando índices de payload...")

    indexes = [
        ("article_id", PayloadSchemaType.KEYWORD),
        ("language",   PayloadSchemaType.KEYWORD),
        ("section",    PayloadSchemaType.KEYWORD),
        ("chunk_index", PayloadSchemaType.INTEGER),
    ]

    for field, schema_type in indexes:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field,
            field_schema=schema_type,
        )
        print(f"  Índice creado: {field} ({schema_type})")


def verify(client: QdrantClient):
    print("\nVerificando colección...")
    info = client.get_collection(COLLECTION_NAME)
    print(f"  Nombre:      {COLLECTION_NAME}")
    print(f"  Dimensiones: {info.config.params.vectors.size}")
    print(f"  Métrica:     {info.config.params.vectors.distance}")
    print(f"  Vectores:    {info.points_count}")
    print(f"  Estado:      {info.status}")


def main():
    try:
        client = connect(QDRANT_HOST, QDRANT_PORT)
        create_collection(client)
        create_payload_indexes(client)
        verify(client)
        print("\nInicialización Qdrant completada con éxito.")
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
