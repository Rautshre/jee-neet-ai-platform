"""
Central configuration for JEE/NEET Multi-Agent Platform
"""
import os
from pathlib import Path

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR  = DATA_DIR / "pdfs"
VEC_DIR  = DATA_DIR / "vectors"
UPL_DIR  = DATA_DIR / "uploads"

for d in [PDF_DIR, VEC_DIR, UPL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── LLM Provider (set in .env) ───────────────────────────────────────────────
# LLM_PROVIDER = groq | mistral
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "groq").lower()

GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL      = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_MODEL   = os.getenv("MISTRAL_MODEL", "mistral-small-latest")

# ─── Embedding model (local, no API key) ─────────────────────────────────────
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ─── RAG / Chunking ───────────────────────────────────────────────────────────
CHUNK_SIZE           = 800
CHUNK_OVERLAP        = 120
TOP_K_DOCS           = 2
SIMILARITY_THRESHOLD = 0.35

# ─── Exam Metadata ────────────────────────────────────────────────────────────
EXAM_SUBJECTS = {
    "JEE": {
        "Physics":    ["Mechanics", "Thermodynamics", "Optics", "Electrostatics",
                       "Magnetism", "Modern Physics", "Waves", "Current Electricity",
                       "Rotational Motion", "Fluid Mechanics"],
        "Chemistry":  ["Physical Chemistry", "Organic Chemistry", "Inorganic Chemistry",
                       "Chemical Bonding", "Equilibrium", "Electrochemistry",
                       "Coordination Compounds", "Thermodynamics Chem"],
        "Mathematics":["Calculus", "Algebra", "Coordinate Geometry", "Trigonometry",
                       "Vectors & 3D", "Probability", "Matrices & Determinants",
                       "Complex Numbers", "Sequences & Series"],
    },
    "NEET": {
        "Physics":   ["Mechanics", "Thermodynamics", "Optics", "Electrostatics",
                      "Magnetism", "Modern Physics", "Waves"],
        "Chemistry": ["Physical Chemistry", "Organic Chemistry", "Inorganic Chemistry",
                      "Biomolecules", "Polymers", "Environmental Chemistry"],
        "Biology":   ["Cell Biology", "Genetics", "Evolution", "Human Physiology",
                      "Plant Physiology", "Ecology", "Biotechnology",
                      "Diversity of Living Organisms", "Structural Organisation"],
    },
}

HIGH_WEIGHTAGE = {
    "JEE": {
        "Physics":    ["Mechanics", "Electrostatics", "Magnetism", "Modern Physics"],
        "Chemistry":  ["Organic Chemistry", "Chemical Bonding", "Coordination Compounds"],
        "Mathematics":["Calculus", "Coordinate Geometry", "Algebra", "Vectors & 3D"],
    },
    "NEET": {
        "Physics":    ["Mechanics", "Electrostatics", "Modern Physics"],
        "Chemistry":  ["Organic Chemistry", "Inorganic Chemistry", "Biomolecules"],
        "Biology":    ["Human Physiology", "Genetics", "Ecology", "Cell Biology"],
    },
}

HOURS_PER_DAY_DEFAULT = 6
REVISION_BUFFER_DAYS  = 7