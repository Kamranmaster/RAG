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
# Using __file__ means the paths work no matter which folder you run from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load the variables from <root>/.env (e.g. GROQ_API) into os.environ
load_dotenv(PROJECT_ROOT / ".env")

# ---- Paths ----
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfFolder"
TEXT_DIR = DATA_DIR / "text_files"

# ---- Chunking ----
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ---- Embeddings ----
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---- Weaviate (vector database) ----
# Weaviate Cloud: set WEAVIATE_URL and WEAVIATE_API_KEY in .env.
# If WEAVIATE_URL is not set, we connect to a local Weaviate (see docker-compose.yml).
WEAVIATE_URL = os.getenv("WEAVIATE_URL")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
WEAVIATE_HOST = os.getenv("WEAVIATE_HOST", "localhost")
# `or` = also use the default when the variable is set but empty (e.g. "WEAVIATE_PORT=")
WEAVIATE_PORT = int(os.getenv("WEAVIATE_PORT") or "8081")
WEAVIATE_GRPC_PORT = int(os.getenv("WEAVIATE_GRPC_PORT") or "50051")
# Seconds to wait for the first connection. The client default (2 s) is too short for
# the TLS handshake to a distant Weaviate Cloud region on a slow connection.
WEAVIATE_CONNECT_TIMEOUT = 20
# If Weaviate Cloud cannot be reached (timeout, DNS, no internet), use the local Weaviate
# instead for QUESTIONS. `rag ingest` never falls back, so chunks never land in the wrong database.
# A wrong API key is not a connection problem: it still shows as an error.
WEAVIATE_FALLBACK_TO_LOCAL = os.getenv("WEAVIATE_FALLBACK_TO_LOCAL", "true").lower() in ("1", "true", "yes")
# Weaviate collection names must start with a capital letter
COLLECTION_NAME = "PdfDocuments"

# ---- Vector index ----
# Both are approximate nearest-neighbour indexes: much faster than comparing the
# question with every chunk (brute-force kNN). Distance is cosine for both.
#   "hnsw":   in-memory graph (Hierarchical Navigable Small World). Local Weaviate default.
#   "hfresh": vectors grouped into clusters ("postings") on disk; a search scans the
#             clusters closest to the question. Some Weaviate Cloud clusters only allow this one.
# If the server refuses HNSW, the collection is created with HFresh automatically.
VECTOR_INDEX = os.getenv("WEAVIATE_VECTOR_INDEX", "hnsw")

# HFresh: how many clusters one search scans. More = better recall, slower queries.
# 256 is Weaviate's default. None = never change what the collection has.
HFRESH_SEARCH_PROBE = 256

# HNSW (Hierarchical Navigable Small World) graph settings
HNSW_MAX_CONNECTIONS = 16     # links per node in the graph. More = better recall, more memory
HNSW_EF_CONSTRUCTION = 128    # candidate list size while BUILDING the graph. More = better graph, slower ingest
HNSW_EF_SEARCH = 100          # candidate list size while SEARCHING. More = better recall, slower queries
# Note: the distance metric (cosine), max_connections and ef_construction are fixed once
# a collection exists. Only ef_search (HNSW) / search_probe (HFresh) can be changed later.

# ---- Hybrid search (BM25 keyword search + vector search) ----
# alpha = weight of the vector search: 1.0 = pure semantic, 0.0 = pure keyword (BM25)
HYBRID_ALPHA = 0.5
# How the two result lists are merged: "relative_score" (normalise the scores, then add)
# or "ranked" (reciprocal rank fusion: add 1 / (rank + 60))
HYBRID_FUSION = "relative_score"

# ---- LLM ----
GROQ_API_KEY = os.getenv("GROQ_API")
LLM_MODEL = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024
