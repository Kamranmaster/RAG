# RAG

A small Retrieval-Augmented Generation (RAG) project: ask questions about your own PDFs from the terminal.
The PDFs are split into chunks, turned into vectors with a Sentence Transformer model, and stored in ChromaDB.
For each question, the closest chunks are retrieved and passed to a Groq-hosted LLM, which writes the answer.

## How it works

```
PDFs ──► load ──► split ──► embed ──► ChromaDB          (rag ingest)

question ──► embed ──► retrieve top-k chunks ──► LLM ──► answer + sources   (rag ask)
```

| Step | Module | What it does |
|------|--------|--------------|
| 1. Load | [loader.py](src/rag/loader.py) | Reads every PDF in `data/pdfFolder/`; each page becomes one document |
| 2. Split | [splitter.py](src/rag/splitter.py) | Cuts pages into ~800-character chunks with 150 characters of overlap |
| 3. Embed | [embeddings.py](src/rag/embeddings.py) | Turns chunks into vectors with `all-MiniLM-L6-v2` |
| 4. Store | [vectorstore.py](src/rag/vectorstore.py) | Saves chunks and vectors in ChromaDB (cosine distance) under `data/vector_store/` |
| 5. Retrieve | [retriever.py](src/rag/retriever.py) | Finds the chunks most similar to the question |
| 6. Answer | [pipeline.py](src/rag/pipeline.py), [llm.py](src/rag/llm.py) | Sends the chunks and the question to the LLM and returns the answer, sources and a confidence score |

All settings (paths, chunk size, model names) live in [config.py](src/rag/config.py).

## Setup

You need Python 3.14 and [uv](https://docs.astral.sh/uv/).

1. Install the dependencies:

   ```bash
   uv sync
   ```

2. Get a free API key from [Groq](https://console.groq.com/keys) and create a `.env` file in the project root:

   ```
   GROQ_API=your_groq_api_key
   ```

   `.env` is listed in `.gitignore`, so the key is not committed.

## Usage

Put your PDFs in `data/pdfFolder/`, then build the vector store:

```bash
uv run rag ingest
```

Ask a question:

```bash
uv run rag ask "What is digital watermarking?"
```

Options:

- `--top-k N`: how many chunks to retrieve (default 3)
- `--min-score X`: ignore chunks with a similarity score below `X` (default 0.0)

Example output:

```
Answer:
Digital watermarking is ...

Confidence: 0.71
Sources:
  - data/pdfFolder/Unit IV_Digital_Watermarking.pdf (page 2, score 0.71)
  ...
```

Run `uv run rag ingest` again whenever you add or change PDFs. Chunks get stable IDs, so re-running it updates existing chunks instead of duplicating them.

## Using it from Python

```python
from rag import EmbeddingManager, VectorStore, RAGRetriever, get_llm, ingest, rag_advanced

embeddings = EmbeddingManager()
store = VectorStore()
ingest(embeddings, store)  # only needed once

retriever = RAGRetriever(store, embeddings)
result = rag_advanced("What is digital watermarking?", retriever, get_llm(), top_k=3)
print(result["answer"])
print(result["sources"])
```

## Project layout

```
RAG/
├── data/
│   ├── pdfFolder/      # PDFs to ask questions about
│   ├── text_files/     # sample .txt files (load_text_documents)
│   └── vector_store/   # ChromaDB database (created by `rag ingest`)
├── src/rag/            # the package
├── pyproject.toml
└── .env                # your Groq API key (not committed)
```

## Tech stack

- [LangChain](https://python.langchain.com/): document loaders and text splitting
- [Sentence Transformers](https://www.sbert.net/): embeddings
- [ChromaDB](https://www.trychroma.com/): vector store
- [Groq](https://groq.com/): LLM inference (`openai/gpt-oss-20b` by default)
