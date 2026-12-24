"""
config.py - ONE place for all settings.

Every other module imports its settings from here, so if you want to change
a path or a model name you only edit this file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains pyproject.toml.
# This file lives at <root>/src/rag/config.py, so we go up 3 levels:
#   config.py -> rag/ -> src/ -> <root>
# Using __file__ means the paths work no matter which folder you run from
# (the notebook used "../data", which only works from inside notebook/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load the variables from <root>/.env (e.g. GROQ_API) into os.environ
load_dotenv(PROJECT_ROOT / ".env")

# ---- Paths ----
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfFolder"
TEXT_DIR = DATA_DIR / "text_files"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# ---- Chunking ----
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ---- Embeddings / vector store ----
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "pdf_documents"

# ---- LLM ----
GROQ_API_KEY = os.getenv("GROQ_API")
LLM_MODEL = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024
