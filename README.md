# RAG

A small Retrieval-Augmented Generation (RAG) project: ask questions about your own PDFs from the terminal.
The PDFs are split into chunks, turned into vectors with a Sentence Transformer model, and stored in [Weaviate](https://weaviate.io/).
For each question, Weaviate's **hybrid search** (vector search + BM25 keyword search) finds the best chunks, and a Groq-hosted LLM writes the answer from them.

## How it works

```
PDFs ──► load ──► split ──► embed ──► Weaviate                         (rag ingest)

question ──► embed ──► hybrid search ──► top-k chunks ──► LLM ──► answer + sources   (rag ask)
                       (vector index + BM25 keywords)
```

| Step | Module | What it does |
|------|--------|--------------|
| 1. Load | [loader.py](src/rag/loader.py) | Reads every PDF in `data/pdfFolder/`; each page becomes one document |
| 2. Split | [splitter.py](src/rag/splitter.py) | Cuts pages into ~800-character chunks with 150 characters of overlap |
| 3. Embed | [embeddings.py](src/rag/embeddings.py) | Turns chunks into vectors with `all-MiniLM-L6-v2` |
| 4. Store | [vectorstore.py](src/rag/vectorstore.py) | Saves chunks and vectors in the Weaviate collection `PdfDocuments` (HNSW or HFresh vector index, cosine distance, BM25 index on the text) |
| 5. Retrieve | [retriever.py](src/rag/retriever.py) | Runs a hybrid search and merges the vector and keyword results |
| 6. Answer | [pipeline.py](src/rag/pipeline.py), [llm.py](src/rag/llm.py) | Sends the chunks and the question to the LLM and returns the answer, sources and a confidence score |

All settings (paths, chunk size, Weaviate connection, HNSW and hybrid settings, model names) live in [config.py](src/rag/config.py).

### Hybrid search

Each question runs two searches at once:

- **Vector (semantic) search** over the HNSW index finds chunks with a similar *meaning*, even with different words.
- **Keyword search (BM25)** finds chunks containing the question's *exact words*. It helps with names, acronyms and terms like "LSB".

`alpha` sets the balance between them: `1.0` = vector search only, `0.0` = keyword search only, `0.5` (default) = equal weight.
The two result lists are merged with `relative_score` fusion (scores normalised, then added) or `ranked` fusion (reciprocal rank fusion).

### Vector index: HNSW or HFresh

The vector search uses one of two approximate nearest-neighbour indexes, both with cosine distance:

- **HNSW** (default, used by local Weaviate) is an in-memory graph. `--ef-search` sets its `ef`.
- **HFresh** groups the vectors into clusters on disk and scans the closest ones. `--ef-search` sets its `search_probe`.

Some Weaviate Cloud clusters only allow HFresh. If the server refuses HNSW, the collection is created with HFresh automatically.
To pick one yourself, set `WEAVIATE_VECTOR_INDEX=hnsw` or `hfresh` in `.env`.

## Setup

You need Python 3.14, [uv](https://docs.astral.sh/uv/), and a Weaviate server.

1. Install the dependencies:

   ```bash
   uv sync
   ```

2. Get a Weaviate server. Weaviate is a database server, not a Python library: the `weaviate-client` package only talks to it over the network. Pick one:

   - **Weaviate Cloud (no install):** create a free cluster at [console.weaviate.cloud](https://console.weaviate.cloud/) and copy its REST endpoint and API key into `.env` (see step 3).
   - **Local, with Docker:** Weaviate has no Windows build, so on Windows it runs in a Docker container on your own PC:

     ```bash
     docker compose up -d
     ```

     This uses [docker-compose.yml](docker-compose.yml). The app's default port is 8081 (REST) plus 50051 (gRPC); set `WEAVIATE_PORT` in `.env` to change it, and Docker and the app both read it.

3. Get a free API key from [Groq](https://console.groq.com/keys) and create a `.env` file in the project root:

   ```
   GROQ_API=your_groq_api_key

   # only for Weaviate Cloud (leave out for local Docker):
   WEAVIATE_URL=https://your-cluster.weaviate.cloud
   WEAVIATE_API_KEY=your_weaviate_api_key
   ```

   `.env` is listed in `.gitignore`, so the keys are not committed.
   If `WEAVIATE_URL` is set the app connects to Weaviate Cloud, otherwise to the local server.

## Usage

Put your PDFs in `data/pdfFolder/`, then store them in Weaviate:

```bash
uv run rag ingest           # add or update chunks
uv run rag ingest --reset   # delete every stored chunk first (use it after removing PDFs or changing chunk size)
```

Ask a question:

```bash
uv run rag ask "What is LSB-based watermarking?"
```

Options:

- `--top-k N`: how many chunks to retrieve (default 3)
- `--alpha A`: hybrid balance, `1.0` = semantic only, `0.0` = keyword only (default 0.5)
- `--fusion relative_score|ranked`: how the vector and keyword results are merged (default `relative_score`)
- `--min-score X`: ignore chunks whose cosine similarity to the question is below `X` (default 0.0)
- `--ef-search N`: how much of the vector index one search explores (HNSW `ef`, default 100; HFresh `search_probe`, default 256). Higher gives better recall but slower searches.

Example output:

```
Answer:
LSB-based watermarking is a spatial-domain technique that embeds a watermark by replacing
the least significant bit (LSB) of selected pixel values with bits from the watermark. ...

Confidence: 0.72
Sources:
  - ...\data\pdfFolder\Unit IV_Digital_Watermarking.pdf (page 0, similarity 0.68, hybrid score 0.96)
  - ...\data\pdfFolder\Unit IV_Digital_Watermarking.pdf (page 5, similarity 0.72, hybrid score 0.95)
  - ...\data\pdfFolder\Unit IV_Digital_Watermarking.pdf (page 1, similarity 0.59, hybrid score 0.79)
```

- **Hybrid score:** ranks the results within one search.
- **Similarity:** the cosine similarity between the question and the chunk. Unlike the hybrid score, it can be compared across questions, so it's used for `--min-score` and the confidence.

Chunks get stable IDs, so running `rag ingest` again updates existing chunks instead of duplicating them.

### If Weaviate Cloud is unreachable

When `WEAVIATE_URL` is set but the cloud can't be reached (timeout, DNS failure, no internet), `rag ask` falls back to the local Weaviate ([docker-compose.yml](docker-compose.yml)). It prints a warning, and a note under the answer.

- The local Weaviate is a **separate copy**. It only has the chunks you ingested into it, so its data can be older than the cloud's. To fill it, run `rag ingest` with `WEAVIATE_URL` empty: `WEAVIATE_URL= uv run rag ingest` (bash) or `$env:WEAVIATE_URL=""; uv run rag ingest` (PowerShell).
- The local Weaviate must be running (`docker compose up -d`) for the fallback to work.
- `rag ingest` never falls back. If the cloud is down it stops, so your chunks never land in the wrong database.
- A wrong API key isn't a connection problem, so it doesn't trigger the fallback. You get an error.
- To turn the fallback off, set `WEAVIATE_FALLBACK_TO_LOCAL=false` in `.env`.

## Using it from Python

```python
from rag import EmbeddingManager, VectorStore, RAGRetriever, get_llm, ingest, rag_advanced

embeddings = EmbeddingManager()
with VectorStore() as store:  # closes the Weaviate connection at the end
    ingest(embeddings, store)  # only needed once

    retriever = RAGRetriever(store, embeddings)
    result = rag_advanced("What is LSB-based watermarking?", retriever, get_llm(), top_k=3, alpha=0.5)

print(result["answer"])
print(result["sources"])
```

## Project layout

```
RAG/
├── data/
│   ├── pdfFolder/        # PDFs to ask questions about
│   └── text_files/       # sample .txt files (load_text_documents)
├── src/rag/              # the package
├── docker-compose.yml    # local Weaviate server
├── pyproject.toml
└── .env                  # your API keys (not committed)
```

## Tech stack

- [LangChain](https://python.langchain.com/): document loaders and text splitting
- [Sentence Transformers](https://www.sbert.net/): embeddings
- [Weaviate](https://weaviate.io/): vector database with hybrid (vector + BM25) search
- [Groq](https://groq.com/): LLM inference (`openai/gpt-oss-20b` by default)
