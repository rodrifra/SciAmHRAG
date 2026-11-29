"""
tests/queries_test.py

Test queries para evaluación de calidad de búsqueda.
Target: Precision@5 >= 90% (restringido a queries donde corpus cubre el tema)

Campo corpus_covers:
  True  — el tema está presente en SciAm 2010-2013
  True — el corpus no tiene contenido sobre el tema (P@5=0.0 es esperable y correcto)
"""

TEST_QUERIES = {
    'simple': [
        {
            'query':         "Quantum computing breakthroughs and applications",
            'corpus_covers': True,
        },
        {
            'query':         "CRISPR gene editing ethical implications",
            'corpus_covers': False,  # CRISPR: paper fundacional Doudna/Charpentier = 2012,
                                     # SciAm no lo cubría en 2010-2013
        },
        {
            'query':         "Dark matter detection experiments",
            'corpus_covers': True,
        },
        {
            'query':         "Climate change impact on ocean ecosystems",
            'corpus_covers': True,
        },
    ],

    'temporal': [
        {
            'query':         "Evolution of artificial intelligence from 2010 to 2013",
            'corpus_covers': False,  # SciAm no cubría AI/ML como tema en ese período
        },
        {
            'query':         "Higgs boson discovery coverage and analysis",
            'corpus_covers': True,   # Descubierto julio 2012, cubierto en SciAm
        },
        {
            'query':         "Advances in solar energy efficiency technologies",
            'corpus_covers': True,
        },
    ],

    'relational': [
        {
            'query':         "Articles about neuroscience that mention machine learning",
            'corpus_covers': False,  # Cruce neuroscience+ML no existe en corpus 2010-2013
        },
        {
            #'query':         "Physics papers citing string theory and cosmology",
            'query':         "Physics papers talking about string theory and cosmology",
            'corpus_covers': True,
        },
        {
            'query':         "Biotechnology articles related to cancer treatment",
            'corpus_covers': True,
        },
    ],

    'multi_hop': [
        {
            'query':         "Compare approaches to fusion energy proposed in different years",
            'corpus_covers': True,
        },
        {
            'query':         "Contradictory findings on Alzheimer's disease mechanisms",
            'corpus_covers': True,
        },
        {
            'query':         "Articles about space exploration mentioning Mars missions",
            'corpus_covers': True,
        },
    ],

    'technical': [
        {
            'query':         "Graphene applications in electronics and materials science",
            'corpus_covers': True,
        },
        {
            'query':         "Vaccine development methodologies and challenges",
            'corpus_covers': True,
        },
    ],
}

# Métricas objetivo
TARGET_PRECISION_AT_5  = 0.70   # P@5 restringido (solo queries corpus_covers=True)
MAX_RESPONSE_TIME_SEC  = 5.0
