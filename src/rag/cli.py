"""
cli.py - the `rag` terminal command.

    uv run rag ingest                      # build the vector store from data/pdfFolder
    uv run rag ask "your question here"    # ask a question
"""

import argparse

from rag.embeddings import EmbeddingManager
from rag.llm import get_llm
from rag.pipeline import ingest, rag_advanced
from rag.retriever import RAGRetriever
from rag.vectorstore import VectorStore


def main():
    parser = argparse.ArgumentParser(prog="rag", description="Ask questions about your PDFs")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="load, chunk and embed the PDFs in data/pdfFolder")

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--min-score", type=float, default=0.0)

    args = parser.parse_args()

    embedding_manager = EmbeddingManager()
    vector_store = VectorStore()

    if args.command == "ingest":
        ingest(embedding_manager, vector_store)
        return

    # command == "ask"
    if vector_store.count() == 0:
        print("The vector store is empty. Run `uv run rag ingest` first.")
        return

    retriever = RAGRetriever(vector_store, embedding_manager)
    result = rag_advanced(args.question, retriever, get_llm(), top_k=args.top_k, min_score=args.min_score)

    print("\nAnswer:\n" + result["answer"])
    print(f"\nConfidence: {result['confidence']:.2f}")
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s['source']} (page {s['page']}, score {s['score']:.2f})")


if __name__ == "__main__":
    main()
