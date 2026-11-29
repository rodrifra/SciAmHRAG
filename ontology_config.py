"""
ontology_config.py — Fuente única de verdad para ontología SciAm Knowledge Graph.

ONTOLOGY_CLASSES se genera automáticamente parseando sciam.rdf con owlready2.
Fuente real: el RDF. No editar ONTOLOGY_CLASSES manualmente.

ALIAS_MAP es la única parte que requiere mantenimiento manual:
  añadir entradas cuando aparezcan warnings "Clase desconocida" en los logs.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# ONTOLOGY_CLASSES — generado desde sciam.rdf
# ---------------------------------------------------------------------------

def _load_ontology_classes() -> list[str]:
    """
    Parsea sciam.rdf con owlready2 y retorna la lista de nombres de clase.
    Excluye clases de metadatos no científicas (Article, Author) que están
    en el RDF pero no son clases ontológicas de dominio.
    """
    _NON_DOMAIN = {"Article", "Author"}

    try:
        from owlready2 import get_ontology

        _rdf_path = Path(__file__).resolve().parent / "ontology" / "sciam.rdf"

        if not _rdf_path.exists():
            raise FileNotFoundError(f"RDF no encontrado: {_rdf_path}")

        onto = get_ontology(f"file://{_rdf_path}").load()
        return [cls.name for cls in onto.classes() if cls.name not in _NON_DOMAIN]

    except Exception as e:
        raise RuntimeError(
            f"ontology_config: no se pudo cargar sciam.rdf — {e}\n"
            "Verifica que owlready2 está instalado y que el RDF existe en ontology/sciam.rdf"
        ) from e


ONTOLOGY_CLASSES: list[str] = _load_ontology_classes()


# ---------------------------------------------------------------------------
# ALIAS_MAP — mantenimiento manual
#
# Nombres que el LLM puede devolver → clase canónica en ONTOLOGY_CLASSES.
# No crean nodos propios en FalkorDB — solo redirigen a la clase padre correcta.
#
# Añadir aquí cuando aparezcan warnings "Clase desconocida" en los logs.
# ---------------------------------------------------------------------------

ALIAS_MAP: dict[str, str] = {
    # Compatibilidad hacia atrás
    "BiologyGenetics":          "Biology",
    # Sinónimos astronómicos
    "Astronomy":                "AstrophysicsCosmology",
    "Cosmology":                "AstrophysicsCosmology",
    "SpaceScience":             "AstrophysicsCosmology",
    "SpaceExploration":         "AstrophysicsCosmology",
    "AstronomyObservatoryProject": "AstrophysicsCosmology",
    "AstronomyTechnology":      "AstrophysicsCosmology",
    "RadioAstronomy":           "AstrophysicsCosmology",
    "ObservationalAstronomy":   "AstrophysicsCosmology",
    "ExoplanetScience":         "AstrophysicsCosmology",
    # Física
    "QuantumPhysics":           "QuantumMechanics",
    "Gravitation":              "Physics",
    "StandardModel":            "ParticlePhysics",
    "UnifiedFieldTheory":       "TheoreticalPhysics",
    "LoopQuantumGravity":       "TheoreticalPhysics",
    "LieGroups":                "Mathematics",
    "FiberBundles":             "Mathematics",
    "E8Theory":                 "TheoreticalPhysics",
    "Electricity":              "Physics",
    "Magnetism":                "Physics",
    "Thermodynamics":           "Physics",
    "GeneralRelativity":        "TheoreticalPhysics",
    "AtomicPhysics":            "Physics",
    "PhilosophyOfPhysics":      "TheoreticalPhysics",
    "QuantumChromodynamics":    "ParticlePhysics",
    "SolidStatePhysics":        "CondensedMatterPhysics",
    "RadiationPhysics":         "NuclearPhysics",
    "ExperimentalPhysics":      "Physics",
    # Física v3 — aliases de variantes que Qwen3 puede generar
    "ElectromagneticTheory":    "Electromagnetism",
    "ElectroMagnetism":         "Electromagnetism",
    "StringTheoryPhysics":      "StringTheory",
    # Química
    "EnvironmentalChemistry":   "Chemistry",
    # Matemáticas
    "NumericalAnalysis":        "Mathematics",
    "NumberTheory":             "Mathematics",
    # Historia
    "HistoryScience":           "HistoryOfScience",
    "PhilosophyOfScience":      "HistoryOfScience",
    # Agricultura
    "AgricultureScience":       "Agriculture",
    # Educación
    "EducationScience":         "EducationAndTraining",
    "Education":                "EducationAndTraining",
    # Arte y ciencia
    "ArtScienceIntegration":    "ScienceSociology",
    "ArtScience":               "ScienceSociology",
    # Social
    "Linguistics":              "SocialHumanScience",
    "MilitaryScience":          "PoliticalScience",
    "MilitaryTechnology":       "PoliticalScience",
    "PolicyScience":            "PoliticalScience",
    "LegalScience":             "PoliticalScience",
    "Ethics":                   "ScienceSociology",
    "EthicsInScience":          "ScienceSociology",
    "VotingTheory":             "SocialChoiceTheory",
    "SocialChoice":             "SocialChoiceTheory",
    "PoliticalTheory":          "PoliticalPhilosophy",
    "Philosophy":               "ScienceSociology",
    "Epistemology":             "ScienceSociology",
    "Aesthetics":               "ScienceSociology",
    "ReligiousStudies":         "AnthropologyArchaeology",
    "ReligionAndPhilosophy":    "AnthropologyArchaeology",
    "Epigraphy":                "AnthropologyArchaeology",
    "Archaeology":              "AnthropologyArchaeology",
    "MigrationStudies":         "AnthropologyArchaeology",
    "HumanEvolution":           "Paleoanthropology",
    # Ciencia ciudadana
    "OpenScience":              "CitizenScience",
    "PublicScience":            "CitizenScience",
    # Cognitiva / IA
    "ChildDevelopment":         "Psychology",
    "VideoGameScience":         "CognitiveScience",
    "PhilosophyOfMind":         "CognitiveScience",
    "Phonetics":                "CognitiveScience",
    "ComputationalLinguistics": "ArtificialIntelligence",
    "NaturalLanguageProcessing": "ArtificialIntelligence",
    "ComputerVision":           "ArtificialIntelligence",
    "MachineLearning":          "ArtificialIntelligence",
    # Ingeniería / Tecnología
    "Biomechanics":             "Bioengineering",
    "MechanicalEngineering":    "Engineering",
    "Electronics":              "ComputerScience",
    "OpticalEngineering":       "AerospaceEngineering",
    "Instrumentation":          "AerospaceEngineering",
    "TelescopeFacility":        "AerospaceEngineering",
    "FutureTelescopeFacility":  "AerospaceEngineering",
    "AstronomicalImaging":      "AerospaceEngineering",
    "PetroleumEngineering":     "Engineering",
    "BiomedicalScience":        "BiomedicalEngineering",
    "MedicalEngineering":       "BiomedicalEngineering",
    "Bioinformatics":           "DataScience",
    "SportsScience":            "Physiology",
    # Energía v3
    "RenewableEnergy":          "EnergyScience",
    "CleanEnergy":              "EnergyEfficiency",
    "EnergyConservation":       "EnergyEfficiency",
    # Urbano v3
    "UrbanStudies":             "UrbanScience",
    "CityPlanning":             "UrbanPlanning",
    # Biología
    "Botany":                   "Biology",
    "DevelopmentalBiology":     "Biology",
    "Biophysics":               "Biology",
    "ConservationBiology":      "Biology",
    "Mycology":                 "Biology",
    "Ichthyology":              "EcologyZoology",
    "Ornithology":              "EcologyZoology",
    "ArthropodBiology":         "EcologyZoology",
    "Ethology":                 "EcologyZoology",
    "SocialBehavior":           "EcologyZoology",
    "Primatology":              "EcologyZoology",
    "AnimalBehavior":           "EcologyZoology",
    "AnimalCommunication":      "EcologyZoology",
    "BehavioralEcology":        "EcologyZoology",
    "Zoology":                  "EcologyZoology",
    # Biología marina v3
    "MarineScience":            "MarineBiology",
    "OceanBiology":             "MarineBiology",
    "MarineEcology":            "MarineBiology",
    # Genómica / Biología molecular
    "Epigenetics":              "Genomics",
    "BiologicalRhythm":         "Physiology",
    "Metabolism":               "Physiology",
    "SensoryBiology":           "Physiology",
    # Medicina
    "Psychiatry":               "Medicine",
    "Oncology":                 "Medicine",
    "Neurology":                "Medicine",
    "Endocrinology":            "Medicine",
    "Dermatology":              "Medicine",
    "Cardiology":               "Medicine",
    "Obstetrics":               "Medicine",
    "VeterinaryMedicine":       "Medicine",
    "MedicalResearch":          "ClinicalResearch",
    "CancerBiology":            "ClinicalResearch",
    "CancerResearch":           "ClinicalResearch",
    "NutritionScience":         "PublicHealth",
    "Demography":               "PublicHealth",
    # Neurociencia
    "Neuroanatomy":             "Neuroscience",
    "Neurochemistry":           "Neuroscience",
    "Neurophysiology":          "Neuroscience",
    "NeurodegenerativeDisease": "Neuroscience",
    "Neurotransmitter":         "Neuroscience",
    "NeurodevelopmentalBiology": "Neuroscience",
    "NeuralExtracellularMatrix": "Neuroscience",
    # Ciencias de la Tierra
    "ClimateScience":           "Climatology",
    "Paleoclimatology":         "Climatology",
    "Hydrology":                "WaterResourceScience",
    "Geochemistry":             "Geology",
    "Mineralogy":               "Geology",
    "EnvironmentalScience":     "EarthEnvironmentalScience",
    # Ciencia planetaria
    "PlanetaryFormationTheory": "PlanetaryScience",
    "PlanetThermodynamics":     "PlanetaryScience",
    # Toxicología / Farmacología
    "Toxicology":               "Pharmacology",
    "FoodScience":              "PublicHealth",
}
