"""
rag - a small Retrieval-Augmented Generation package.

This file makes `src/rag/` a package. Whatever is imported here becomes
available directly from `rag`, so users can write

    from rag import EmbeddingManager, VectorStore, RAGRetriever

instead of the longer

    from rag.embeddings import EmbeddingManager
"""

from rag.cli import main
from rag.embeddings import EmbeddingManager
from rag.llm import get_llm
from rag.loader import load_pdf_documents, load_text_documents
from rag.pipeline import ingest, rag_advanced, rag_simple
from rag.retriever import RAGRetriever
from rag.splitter import split_documents
from rag.vectorstore import VectorStore

# __all__ = the public names of the package (what `from rag import *` gives you)
__all__ = [
    "main",
    "EmbeddingManager",
    "get_llm",
    "load_pdf_documents",
    "load_text_documents",
    "ingest",
    "rag_simple",
    "rag_advanced",
    "RAGRetriever",
    "split_documents",
    "VectorStore",
]
