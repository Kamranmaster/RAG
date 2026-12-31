"""
retriever.py - Step 5 of the pipeline: find the chunks that best match a question.

Uses Weaviate HYBRID search, which runs two searches at once and merges them:

  1. Vector (semantic) search: finds chunks whose embedding is close to the question's
     embedding, using the HNSW index. Good for paraphrases ("car" ~ "automobile").
  2. Keyword search (BM25): finds chunks containing the question's words, weighted
     by how rare each word is. Good for names, acronyms and exact terms ("DWT", "LSB").

`alpha` sets the balance: 1.0 = only vector search, 0.0 = only BM25, 0.5 = equal weight.
`fusion` sets how the two ranked lists are merged into one (see config.py).
"""

from typing import Any

import numpy as np
from weaviate.classes.query import HybridFusion, MetadataQuery

from rag.config import HYBRID_ALPHA, HYBRID_FUSION
from rag.embeddings import EmbeddingManager
from rag.vectorstore import VECTOR_NAME, VectorStore

FUSION_TYPES = {
    "relative_score": HybridFusion.RELATIVE_SCORE,
    "ranked": HybridFusion.RANKED,
}


class RAGRetriever:
    """Handles query-based hybrid retrieval from the Weaviate vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        alpha: float = HYBRID_ALPHA,
        fusion: str = HYBRID_FUSION,
        ef_search: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Args:
            query: the search query
            top_k: number of top results to return
            score_threshold: minimum cosine similarity between the question and a chunk
            alpha: weight of vector search vs keyword search (1.0 = semantic only, 0.0 = BM25 only)
            fusion: "relative_score" or "ranked", how the two result lists are merged
            ef_search: HNSW candidate list size (None = keep the collection's current value).
                       Weaviate uses at least top_k candidates.
        Returns:
            list of dictionaries containing retrieved documents and metadata, best match first
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        if fusion not in FUSION_TYPES:
            raise ValueError(f"fusion must be one of {list(FUSION_TYPES)}")

        print(f"Retrieving documents for query: '{query}'")
        print(f"Top K: {top_k}, Score threshold: {score_threshold}, alpha: {alpha}, fusion: {fusion}")

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        if ef_search is not None:
            self.vector_store.set_search_size(ef_search)

        try:
            response = self.vector_store.collection.query.hybrid(
                query=query,                        # text for the BM25 keyword search
                vector=query_embedding.tolist(),    # vector for the HNSW semantic search
                alpha=alpha,
                fusion_type=FUSION_TYPES[fusion],
                query_properties=["content"],       # BM25 searches only the chunk text
                limit=top_k,
                include_vector=True,                # so we can compute the cosine similarity below
                return_metadata=MetadataQuery(score=True),
            )
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []

        retrieved_docs = []
        for rank, obj in enumerate(response.objects, start=1):
            # The hybrid score only ranks results within one search (the best one is often ~1.0),
            # so we also compute the real cosine similarity, which is comparable across questions.
            # It is used for `score_threshold` and as the answer's confidence.
            similarity_score = _cosine_similarity(query_embedding, np.asarray(obj.vector[VECTOR_NAME]))
            if similarity_score < score_threshold:
                continue
            properties = dict(obj.properties)
            content = properties.pop("content")
            retrieved_docs.append(
                {
                    "id": str(obj.uuid),
                    "content": content,
                    "metadata": properties,
                    "similarity_score": similarity_score,
                    "hybrid_score": obj.metadata.score,
                    "rank": rank,
                }
            )

        if retrieved_docs:
            print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
        else:
            print("No documents found")
        return retrieved_docs


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
