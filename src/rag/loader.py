"""
loader.py - Step 1 of the pipeline: read files from disk into LangChain Documents.
"""

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader, TextLoader
from langchain_core.documents import Document

from rag.config import PDF_DIR, TEXT_DIR


def load_text_documents(folder: str | Path = TEXT_DIR) -> list[Document]:
    """Load every .txt file in `folder` (and its sub-folders)."""
    loader = DirectoryLoader(
        str(folder),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} text documents from {folder}")
    return documents


def load_pdf_documents(folder: str | Path = PDF_DIR) -> list[Document]:
    """Load every .pdf file in `folder`. Each PDF page becomes one Document."""
    loader = DirectoryLoader(
        str(folder),
        glob="**/*.pdf",
        loader_cls=PyMuPDFLoader,
        show_progress=False,
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} PDF pages from {folder}")
    return documents
