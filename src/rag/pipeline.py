"""
pipeline.py - glue: uses the other modules together.

    ingest():       load -> split -> embed -> store      (run once, or when PDFs change)
    rag_simple():   retrieve (hybrid search) -> prompt -> LLM answer
    rag_advanced(): same, plus sources and a confidence score
"""

from rag.config import HYBRID_ALPHA, HYBRID_FUSION
from rag.embeddings import EmbeddingManager
from rag.loader import load_pdf_documents
from rag.retriever import RAGRetriever
from rag.splitter import split_documents
from rag.vectorstore import VectorStore


def ingest(embedding_manager: EmbeddingManager, vector_store: VectorStore) -> int:
    """Load every PDF, chunk it, embed it and save it in the vector store."""
    documents = load_pdf_documents()
    chunks = split_documents(documents)
    if not chunks:
        print("No chunks to add")
        return 0
    embeddings = embedding_manager.generate_embeddings([c.page_content for c in chunks])
    vector_store.add_documents(chunks, embeddings)
    return len(chunks)


def rag_simple(query: str, retriever: RAGRetriever, llm, top_k: int = 3, alpha: float = HYBRID_ALPHA) -> str:
    """Retrieve context and generate a plain-text answer."""
    results = retriever.retrieve(query, top_k=top_k, alpha=alpha)
    context = "\n\n".join(doc["content"] for doc in results) if results else ""
    if not context:
        return "No relevant context found to answer the question"

    prompt = f"""Use the following context to answer the question precisely and concisely.

Context:
{context}

Question: {query}

Answer:"""
    response = llm.invoke(prompt)
    return response.content


def rag_advanced(
    query: str,
    retriever: RAGRetriever,
    llm,
    top_k: int = 5,
    min_score: float = 0.2,
    return_context: bool = False,
    ef_search: int | None = None,
    alpha: float = HYBRID_ALPHA,
    fusion: str = HYBRID_FUSION,
) -> dict:
    """Like rag_simple, but also returns the sources and a confidence score."""
    results = retriever.retrieve(
        query, top_k, score_threshold=min_score, alpha=alpha, fusion=fusion, ef_search=ef_search
    )
    if not results:
        return {"answer": "No relevant context found", "sources": [], "confidence": 0.0, "context": ""}

    context = "\n\n".join(doc["content"] for doc in results)
    sources = [
        {
            "source": doc["metadata"].get("source_file", doc["metadata"].get("source", "unknown")),
            "page": doc["metadata"].get("page", "unknown"),
            "score": doc["similarity_score"],
            "hybrid_score": doc["hybrid_score"],
            "preview": doc["content"][:120] + "...",
        }
        for doc in results
    ]
    confidence = max(doc["similarity_score"] for doc in results)

    prompt = f"""Use the following context to answer the question concisely.
Context:
{context}

Question: {query}

Answer:"""
    response = llm.invoke(prompt)

    output = {"answer": response.content, "sources": sources, "confidence": confidence}
    if return_context:
        output["context"] = context
    return output
