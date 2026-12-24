"""
vectorstore.py - Step 4 of the pipeline: save chunks + their vectors in ChromaDB.
"""

import hashlib
import os
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from rag.config import COLLECTION_NAME, VECTOR_STORE_DIR


class VectorStore:
    """Manages document embeddings in a ChromaDB vector store"""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        persist_directory: str | Path = VECTOR_STORE_DIR,
    ):
        """
        Args:
            collection_name: name of the ChromaDB collection
            persist_directory: directory where the vector store is saved
        """
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)
        self.client = None
        self.collection = None
        self._initialize_store()

    def _get_or_create_collection(self):
        # Use COSINE distance. Chroma's default is L2 (squared euclidean, range 0..4),
        # which makes `1 - distance` negative for most chunks, so the retriever filtered everything out.
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "PDF document embeddings for RAG"},
            configuration={"hnsw": {"space": "cosine"}},
        )

    def _initialize_store(self):
        """Initialize ChromaDB client and collection"""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self._get_or_create_collection()

            # The distance metric cannot be changed on an existing collection:
            # if an old L2 collection exists, drop it and recreate it with cosine distance
            space = self.collection.configuration.get("hnsw", {}).get("space")
            if space != "cosine":
                print(f"Existing collection uses '{space}' distance -> recreating it with cosine distance")
                self.client.delete_collection(self.collection_name)
                self.collection = self._get_or_create_collection()

            print(f"Vector store initialized. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def count(self) -> int:
        """Number of chunks stored in the collection"""
        return self.collection.count()

    def add_documents(self, documents: list[Any], embeddings: np.ndarray):
        """
        Add documents and their embeddings to the vector store
        Args:
            documents: list of LangChain Documents
            embeddings: corresponding embeddings for the documents
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        print(f"Adding {len(documents)} documents to vector store ..")

        ids, metadatas, documents_text, embeddings_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            # stable id for each chunk (same chunk -> same id, so re-running does not create duplicates)
            key = f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{i}|{doc.page_content}"
            ids.append(f"doc_{hashlib.md5(key.encode('utf-8')).hexdigest()}")

            metadata = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        # upsert = insert new ids, overwrite existing ones
        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text,
            )
            print(f"Successfully added {len(documents)} documents to vector store")
            print(f"Total documents in collection: {self.collection.count()}")
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
