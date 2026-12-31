"""
vectorstore.py - Step 4 of the pipeline: save chunks + their vectors in Weaviate.

We compute the vectors ourselves (sentence-transformers, see embeddings.py) and send
them to Weaviate, so the collection uses a "self-provided" vector. Weaviate also
builds a BM25 keyword index on the `content` text, which hybrid search uses.
"""

from typing import Any

import httpx
import numpy as np
import weaviate
from weaviate.classes.config import Configure, DataType, Property, Reconfigure, Tokenization, VectorDistances
from weaviate.classes.init import AdditionalConfig, Auth, Timeout
from weaviate.collections.classes.config import VectorIndexConfigHFresh, VectorIndexConfigHNSW
from weaviate.exceptions import (
    UnexpectedStatusCodeError,
    WeaviateConnectionError,
    WeaviateGRPCUnavailableError,
    WeaviateStartUpError,
    WeaviateTimeoutError,
)
from weaviate.util import generate_uuid5

from rag.config import (
    COLLECTION_NAME,
    HFRESH_SEARCH_PROBE,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_MAX_CONNECTIONS,
    VECTOR_INDEX,
    WEAVIATE_API_KEY,
    WEAVIATE_CONNECT_TIMEOUT,
    WEAVIATE_FALLBACK_TO_LOCAL,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_HOST,
    WEAVIATE_PORT,
    WEAVIATE_URL,
)

# Name of the collection's (only) vector. Weaviate calls an unnamed self-provided vector "default".
VECTOR_NAME = "default"


# Errors that mean "the server could not be reached" (timeouts, DNS, refused connections).
# Not included on purpose: a wrong API key (UnexpectedStatusCodeError 401) and other
# configuration errors, so a fallback never hides a mistake in .env.
CONNECTION_ERRORS = (
    httpx.TransportError,           # raw timeouts / TLS handshake failures from the HTTP library
    TimeoutError,
    WeaviateConnectionError,
    WeaviateStartUpError,           # e.g. the cluster's hostname cannot be resolved
    WeaviateTimeoutError,
    WeaviateGRPCUnavailableError,
)


def _additional_config() -> AdditionalConfig:
    return AdditionalConfig(timeout=Timeout(init=WEAVIATE_CONNECT_TIMEOUT))


def connect_local() -> weaviate.WeaviateClient:
    """Connect to the local Weaviate (docker-compose.yml)."""
    print(f"Connecting to local Weaviate: {WEAVIATE_HOST}:{WEAVIATE_PORT} (gRPC {WEAVIATE_GRPC_PORT})")
    return weaviate.connect_to_local(
        host=WEAVIATE_HOST, port=WEAVIATE_PORT, grpc_port=WEAVIATE_GRPC_PORT, additional_config=_additional_config()
    )


def connect(allow_fallback: bool = WEAVIATE_FALLBACK_TO_LOCAL) -> tuple[weaviate.WeaviateClient, str]:
    """
    Connect to Weaviate Cloud if WEAVIATE_URL is set, otherwise to a local Weaviate.
    If the cloud cannot be reached and `allow_fallback` is True, try the local Weaviate instead.
    Returns (client, "cloud" or "local").
    """
    if not WEAVIATE_URL:
        return connect_local(), "local"

    if not WEAVIATE_API_KEY:
        raise ValueError("WEAVIATE_URL is set but WEAVIATE_API_KEY is not. Add it to the .env file.")
    print(f"Connecting to Weaviate Cloud: {WEAVIATE_URL}")
    try:
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
            additional_config=_additional_config(),
        )
        return client, "cloud"
    except CONNECTION_ERRORS as cloud_error:
        if not allow_fallback:
            raise
        print(f"\nWARNING: cannot reach Weaviate Cloud ({type(cloud_error).__name__}: {cloud_error}).")
        print("Falling back to the LOCAL Weaviate. Its data can be older than the cloud's.\n")
        try:
            return connect_local(), "local"
        except CONNECTION_ERRORS as local_error:
            raise WeaviateConnectionError(
                f"Weaviate Cloud is unreachable ({cloud_error}) and so is the local Weaviate ({local_error})."
            ) from local_error


class VectorStore:
    """Manages document chunks and their embeddings in a Weaviate collection"""

    def __init__(self, collection_name: str = COLLECTION_NAME, allow_fallback: bool = WEAVIATE_FALLBACK_TO_LOCAL):
        """
        Args:
            collection_name: name of the Weaviate collection (must start with a capital letter)
            allow_fallback: use the local Weaviate if Weaviate Cloud cannot be reached.
                            Keep it False when WRITING (ingest), so chunks never land in the wrong database.
        """
        self.collection_name = collection_name
        self.allow_fallback = allow_fallback
        self.client = None
        self.collection = None
        self.location = None  # "cloud" or "local": where we are actually connected
        self._initialize_store()

    @property
    def fell_back_to_local(self) -> bool:
        """True if Weaviate Cloud was configured but we are connected to the local Weaviate"""
        return bool(WEAVIATE_URL) and self.location == "local"

    # `with VectorStore() as store:` closes the connection at the end
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Close the connection to Weaviate"""
        if self.client is not None:
            self.client.close()
            self.client = None

    @staticmethod
    def _vector_index_config(index_type: str):
        """Settings for the vector index, all using cosine distance"""
        if index_type == "hnsw":
            return Configure.VectorIndex.hnsw(
                distance_metric=VectorDistances.COSINE,
                max_connections=HNSW_MAX_CONNECTIONS,
                ef_construction=HNSW_EF_CONSTRUCTION,
                ef=HNSW_EF_SEARCH,
            )
        if index_type == "hfresh":
            return Configure.VectorIndex.hfresh(
                distance_metric=VectorDistances.COSINE,
                search_probe=HFRESH_SEARCH_PROBE,
            )
        raise ValueError(f"Unknown vector index type '{index_type}'. Use 'hnsw' or 'hfresh'.")

    def _create_collection(self):
        try:
            self._create_collection_with(VECTOR_INDEX)
        except UnexpectedStatusCodeError as e:
            # Some servers (e.g. Weaviate Cloud clusters) only allow certain index types,
            # and answer 422 CONFIG_NOT_ALLOWED. Fall back to HFresh if HNSW is refused.
            refused = e.status_code == 422 and "CONFIG_NOT_ALLOWED" in str(e) and "vector_index_type" in str(e)
            if not (refused and VECTOR_INDEX == "hnsw" and "hfresh" in str(e)):
                raise
            print("This Weaviate server does not allow an HNSW index -> using HFresh instead")
            self._create_collection_with("hfresh")

    def _create_collection_with(self, index_type: str):
        self.client.collections.create(
            name=self.collection_name,
            description="PDF document chunks for RAG",
            # We send our own vectors (self-provided), indexed with HNSW or HFresh
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=self._vector_index_config(index_type),
            ),
            properties=[
                # `content` is the text BM25 (keyword search) looks at
                Property(name="content", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
                # metadata: stored and filterable, but not part of keyword search
                Property(name="source", data_type=DataType.TEXT, tokenization=Tokenization.FIELD, index_searchable=False),
                Property(name="title", data_type=DataType.TEXT, index_searchable=False),
                Property(name="page", data_type=DataType.INT),
                Property(name="total_pages", data_type=DataType.INT),
                Property(name="doc_index", data_type=DataType.INT),
                Property(name="content_length", data_type=DataType.INT),
            ],
        )

    def _initialize_store(self):
        """Connect to Weaviate and create the collection if it does not exist"""
        try:
            self.client, self.location = connect(allow_fallback=self.allow_fallback)
            if not self.client.collections.exists(self.collection_name):
                print(f"Creating collection {self.collection_name}")
                self._create_collection()
            self.collection = self.client.collections.use(self.collection_name)

            if self.index_type() == "hnsw":
                # The graph-building settings cannot be changed on an existing collection
                hnsw = self.index_config()
                if (hnsw.max_connections, hnsw.ef_construction) != (HNSW_MAX_CONNECTIONS, HNSW_EF_CONSTRUCTION):
                    print(
                        "Note: the existing HNSW index was built with "
                        f"max_connections={hnsw.max_connections}, ef_construction={hnsw.ef_construction}. "
                        "Run `rag ingest --reset` to rebuild it with the config.py values."
                    )
                self.set_search_size(HNSW_EF_SEARCH)
            elif HFRESH_SEARCH_PROBE is not None:
                self.set_search_size(HFRESH_SEARCH_PROBE)

            print(f"Vector store initialized. Collection: {self.collection_name}")
            print(f"Vector index: {self.index_type()} {self._describe_index()}")
            print(f"Existing documents in collection: {self.count()}")
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            self.close()
            raise

    def index_config(self):
        """The settings the collection's vector index actually uses"""
        return self.collection.config.get().vector_config[VECTOR_NAME].vector_index_config

    def index_type(self) -> str:
        """'hnsw' or 'hfresh'"""
        return self.index_config().vector_index_type()

    def _describe_index(self) -> str:
        cfg = self.index_config()
        if isinstance(cfg, VectorIndexConfigHNSW):
            return (
                f"(distance={cfg.distance_metric.value}, max_connections={cfg.max_connections}, "
                f"ef_construction={cfg.ef_construction}, ef={cfg.ef})"
            )
        if isinstance(cfg, VectorIndexConfigHFresh):
            return f"(distance={cfg.distance_metric.value}, search_probe={cfg.search_probe})"
        return ""

    def set_search_size(self, size: int):
        """
        Change how much of the index one vector search explores. More = better recall, slower.
          HNSW:   ef = candidates kept while walking the graph
          HFresh: search_probe = how many vector clusters (postings) are scanned
        This is the only index setting Weaviate lets you change after the collection is created.
        """
        cfg = self.index_config()
        if isinstance(cfg, VectorIndexConfigHNSW):
            if cfg.ef == size:
                return
            update = Reconfigure.VectorIndex.hnsw(ef=size)
            name = "ef"
        elif isinstance(cfg, VectorIndexConfigHFresh):
            if cfg.search_probe == size:
                return
            update = Reconfigure.VectorIndex.hfresh(search_probe=size)
            name = "search_probe"
        else:
            print(f"Search size cannot be set for a {self.index_type()} index")
            return
        self.collection.config.update(
            vector_config=Reconfigure.Vectors.update(name=VECTOR_NAME, vector_index_config=update)
        )
        print(f"{self.index_type().upper()} {name} set to {size}")

    def count(self) -> int:
        """Number of chunks stored in the collection"""
        return self.collection.aggregate.over_all(total_count=True).total_count

    def delete_all(self):
        """Delete the collection (all chunks) and create it again, empty"""
        self.client.collections.delete(self.collection_name)
        self._create_collection()
        self.collection = self.client.collections.use(self.collection_name)
        print(f"Collection {self.collection_name} emptied")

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

        # batch = send many objects per request instead of one request per chunk
        with self.collection.batch.fixed_size(batch_size=100) as batch:
            for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
                # stable id for each chunk (same chunk -> same id, so re-running overwrites instead of duplicating)
                key = f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{i}|{doc.page_content}"
                properties = {
                    "content": doc.page_content,
                    "source": str(doc.metadata.get("source", "")),
                    "title": str(doc.metadata.get("title", "")),
                    "page": int(doc.metadata.get("page", 0)),
                    "total_pages": int(doc.metadata.get("total_pages", 0)),
                    "doc_index": i,
                    "content_length": len(doc.page_content),
                }
                batch.add_object(properties=properties, vector=embedding.tolist(), uuid=generate_uuid5(key))

        failed = self.collection.batch.failed_objects
        if failed:
            print(f"Error: {len(failed)} documents could not be added. First error: {failed[0].message}")
        print(f"Successfully added {len(documents) - len(failed)} documents to vector store")
        print(f"Total documents in collection: {self.count()}")
