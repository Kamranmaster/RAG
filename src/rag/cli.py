"""
cli.py - the `rag` terminal command.

    uv run rag ingest                      # store the PDFs from data/pdfFolder in Weaviate
    uv run rag ingest --reset              # empty the collection first, then store them
    uv run rag ask "your question here"    # ask a question (hybrid search)
"""

import argparse
import sys

from weaviate.exceptions import UnexpectedStatusCodeError

from rag.config import HYBRID_ALPHA, HYBRID_FUSION, WEAVIATE_FALLBACK_TO_LOCAL, WEAVIATE_URL
from rag.embeddings import EmbeddingManager
from rag.llm import get_llm
from rag.pipeline import ingest, rag_advanced
from rag.retriever import FUSION_TYPES, RAGRetriever
from rag.vectorstore import CONNECTION_ERRORS, VectorStore


def main():
    # LLM answers can contain characters (e.g. "‑", "—") that the Windows cp1252 console encoding cannot print
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="rag", description="Ask questions about your PDFs")
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="load, chunk and embed the PDFs in data/pdfFolder")
    ing.add_argument("--reset", action="store_true", help="delete every stored chunk before ingesting")

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--min-score", type=float, default=0.0, help="minimum cosine similarity of a chunk")
    ask.add_argument(
        "--alpha", type=float, default=HYBRID_ALPHA,
        help="hybrid balance: 1.0 = semantic (vector) only, 0.0 = keyword (BM25) only",
    )
    ask.add_argument("--fusion", choices=list(FUSION_TYPES), default=HYBRID_FUSION, help="how vector and BM25 results are merged")
    ask.add_argument("--ef-search", type=int, default=None, help="vector index search size: HNSW ef or HFresh search_probe (higher = better recall, slower)")

    args = parser.parse_args()
    if args.command == "ask" and not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0.0 and 1.0")

    embedding_manager = EmbeddingManager()
    try:
        # Questions may fall back to the local Weaviate; ingest never does (it writes data)
        vector_store = VectorStore(allow_fallback=(args.command == "ask" and WEAVIATE_FALLBACK_TO_LOCAL))
    except CONNECTION_ERRORS:
        if args.command == "ingest" and WEAVIATE_URL:
            print(
                "\nCould not reach Weaviate Cloud. Ingest does not fall back to the local Weaviate, "
                "so your chunks don't end up in the wrong database. Try again when the connection is back."
            )
        else:
            print(
                "\nCould not reach Weaviate. Start the local server with `docker compose up -d`, "
                "or set WEAVIATE_URL and WEAVIATE_API_KEY in .env to use Weaviate Cloud."
            )
        sys.exit(1)
    except UnexpectedStatusCodeError as e:
        if e.status_code not in (401, 403):
            raise
        print("\nWeaviate rejected the API key. Check WEAVIATE_API_KEY in .env (and that it belongs to WEAVIATE_URL's cluster).")
        sys.exit(1)

    with vector_store:
        if args.command == "ingest":
            if args.reset:
                vector_store.delete_all()
            ingest(embedding_manager, vector_store)
            return

        # command == "ask"
        if vector_store.count() == 0:
            if vector_store.fell_back_to_local:
                print(
                    "Weaviate Cloud is unreachable and the local Weaviate has no chunks yet. To fill it, run:\n"
                    "    WEAVIATE_URL= uv run rag ingest      (bash)\n"
                    '    $env:WEAVIATE_URL=""; uv run rag ingest   (PowerShell)'
                )
            else:
                print("The vector store is empty. Run `uv run rag ingest` first.")
            return

        retriever = RAGRetriever(vector_store, embedding_manager)
        result = rag_advanced(
            args.question, retriever, get_llm(),
            top_k=args.top_k, min_score=args.min_score, ef_search=args.ef_search,
            alpha=args.alpha, fusion=args.fusion,
        )

    print("\nAnswer:\n" + result["answer"])
    print(f"\nConfidence: {result['confidence']:.2f}")
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s['source']} (page {s['page']}, similarity {s['score']:.2f}, hybrid score {s['hybrid_score']:.2f})")
    if vector_store.fell_back_to_local:
        print("\nNote: answered from the LOCAL Weaviate because Weaviate Cloud was unreachable.")


if __name__ == "__main__":
    main()
