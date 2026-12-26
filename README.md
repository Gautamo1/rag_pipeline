# Policy RAG Pipeline

**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) · **Bundled UI:** [`frontend/`](frontend/) (React + Vite)

A FastAPI service and React UI for retrieval-augmented question answering over policy documents. You give it a PDF, DOCX, TXT or Markdown document — by upload or, when explicitly enabled, by URL — and a list of questions; it parses and chunks the document, retrieves the passages most likely to contain the answer, and asks a fine-tuned Mistral-7B reader to answer **from those passages only**.

**The problem it addresses.** Insurance, legal and HR documents are long and dense, and identity questions ("what is the certificate number?") depend on exact strings while meaning-based questions depend on paraphrase. A single retrieval method handles one well and the other poorly, and the model is prone to answering from memory. The project is an exercise in building the retrieval half properly: cleaning and chunking, hybrid dense + keyword retrieval, score fusion, and the security surface that comes with ingesting arbitrary files and URLs.

**What is in this repository**

- `app/` — FastAPI backend: `/query`, `/query-file`, `/ingest`, `/health`, `/index/stats`.
- `frontend/` — React + Vite single-page UI for uploading documents and asking questions.
- `scripts/build_index.py` — offline index builder that embeds every supported file under `data/docs/`.
- `tests/` — pytest suite covering the security guards, API endpoints and retrieval scoring with the ML stack stubbed.
- `rag-api.service` — an example systemd unit.

## Stack

| Layer | Technology |
| --- | --- |
| API | Python, FastAPI, Pydantic, uvicorn, loguru, python-dotenv |
| Retrieval | `sentence-transformers` (`BAAI/bge-base-en-v1.5`), FAISS (`IndexFlatIP`, cosine on normalised embeddings), a pure-Python BM25 scorer |
| Generation | Hugging Face Transformers with `Gautamo1/mistral-7b-rag-reader` (Mistral-7B reader fine-tune) |
| Parsing | `pypdf` (PDF), `python-docx` (DOCX), plain text/Markdown |
| Frontend | React 18, Vite 5 (plain CSS; see `frontend/`) |
| Tests / CI | pytest + FastAPI TestClient (Python 3.11 in CI); Node 22 build + runtime audit for the frontend |

## How it works

```mermaid
flowchart LR
  subgraph Ingest["Ingestion"]
    D["Upload or URL"] --> G["Security guards<br/>SSRF, filename, size limits"]
    G --> P["Parse: pypdf / python-docx / text"]
    P --> C["Clean + chunk<br/>512 words, 64 overlap"]
  end

  C --> E["BGE embedder<br/>shared per process"]
  E --> FI["FAISS IndexFlatIP<br/>normalised dense vectors"]
  C --> KW["BM25 scorer<br/>k1=1.5, b=0.75"]

  subgraph Query["Question time"]
    Q["Question"] --> QE["BGE embed"]
    QE --> FI
    Q --> KW
    FI --> F["Min-max normalise, fuse<br/>0.6 x semantic + 0.4 x BM25"]
    KW --> F
    F --> R["Top-k chunks"]
    R --> GEN["Mistral reader<br/>answers from context only"]
  end
```

### Retrieval

`app/retriever.py` implements the hybrid retriever:

- **Dense side:** chunks are embedded with `BAAI/bge-base-en-v1.5`, normalised, and stored in a FAISS `IndexFlatIP` (inner product on unit vectors = cosine similarity). The model is cached per process in `_MODEL_CACHE` behind a lock, so `/query` and `/query-file` do not reload it per request.
- **Keyword side:** `_bm25_scores` is a dependency-free BM25 implementation (`k1 = 1.5`, `b = 0.75`) over lower-cased, punctuation-stripped tokens, with the usual IDF term and document-length normalisation.
- **Fusion:** the dense scores are mapped back to chunk order from FAISS's returned indices, then each score array is min-max normalised to `[0, 1]` and combined as `alpha * semantic + (1 - alpha) * keyword` with `alpha = 0.6` by default.
- **Header protection:** when `top_k >= 3`, the first chunk (document header / identity fields) is kept in the result set even if it did not rank in the top-k, because names and policy numbers live there.
- Dense-only misses exact identifiers; keyword-only misses paraphrase. The fused score keeps both in play.

### Chunking

`app/ingestion.py` loads each format, strips NULs and normalises whitespace, then applies a sliding word window that splits on paragraph boundaries first and falls back to sentence boundaries for oversized paragraphs. Defaults are `CHUNK_SIZE=512` words with `CHUNK_OVERLAP=64`. PDF extraction also inserts spaces at `camelCase` and sentence boundaries, a small fix for PDFs that lose spacing. Chunks shorter than 20 characters are dropped.

### Persistence and lifetime

- The persisted index lives at `data/index/faiss.index` with chunk metadata at `data/index/chunks.json` (`INDEX_PATH` / `CHUNKS_PATH`). `scripts/build_index.py` builds it offline from `data/docs/`.
- `POST /ingest` saves uploaded files under `data/docs/`, rebuilds the index over **all** supported files in that directory, and writes both files.
- `POST /query` and `POST /query-file` build a temporary in-memory index for that one request and answer questions against it; they do not modify the persisted index.
- `GET /index/stats` reports the persisted chunk count, source filenames and whether the index file exists.
- On startup the lifespan creates `data/docs` and the index directory, constructs the shared `Retriever` (loading the embedding model) and the `Generator` (loading the Mistral reader, tokenizer and optional `torch.compile`). If a persisted index exists it is loaded.

## Security model and limits

- **No authentication or per-user isolation.** Anyone who can reach the API can upload documents (stored under `data/docs/`) and trigger inference. Bind to loopback (`API_HOST=127.0.0.1` in `.env.example`) or place it behind an authenticating proxy. Do not expose it publicly as-is.
- **Remote URL downloads are disabled by default.** `/query` returns `403` unless `ALLOWED_DOWNLOAD_HOSTS` is set (restricted mode) or `ALLOW_UNRESTRICTED_DOWNLOAD=true` is explicitly opted into. When enabled, downloads are SSRF-guarded: only `http`/`https` URLs without embedded credentials; hostnames must resolve exclusively to globally routable addresses (loopback, private, link-local/cloud metadata, CGNAT, multicast and reserved ranges are rejected); redirects are followed manually with each hop re-validated; response bodies are capped at `MAX_DOWNLOAD_BYTES` (default 25 MiB). Google Drive share links are rewritten to direct-download URLs. Residual risk: DNS is resolved just before connecting, so a hostile resolver could rebind between validation and connect; use the host allowlist and/or egress filtering where that matters.
- **Uploads are validated.** `/ingest` and `/query-file` accept only `.pdf`, `.docx`, `.doc`, `.txt`, `.md`; filenames are reduced to a safe basename (no path traversal); uploads are capped at `MAX_UPLOAD_BYTES` (default 25 MiB); content that is actually HTML disguised as a document is rejected.
- **Static frontend mount is conditional.** The API starts even when `frontend/dist` is absent; the SPA is served from `frontend/dist` when it exists.
- `.env` is gitignored and `.env.example` documents all settings without secrets.

## Project structure

```text
rag_pipeline/
├── app/
│   ├── main.py          # FastAPI app, request models, /query, /query-file, /ingest, /health, /index/stats
│   ├── security.py      # URL SSRF guard, upload filename sanitiser, size-limited writer
│   ├── ingestion.py     # PDF/DOCX/TXT/MD loaders, cleaning, chunking
│   ├── retriever.py     # shared BGE embedder, FAISS + BM25 hybrid retrieval, save/load
│   └── generator.py     # Mistral-7B reader wrapper and prompt template
├── scripts/build_index.py
├── tests/               # pytest suite (security, API endpoints, retrieval scoring)
├── frontend/            # React + Vite UI
├── requirements.txt     # full service stack (assumes a pre-installed PyTorch build)
├── requirements-dev.txt # lightweight test/CI stack (no torch/transformers/FAISS)
├── .env.example
└── rag-api.service      # example systemd unit
```

## Setup

Requirements: Python 3.11+ (CI runs the tests on 3.11; they were also run on 3.12) and, for the bundled UI, Node 18+ with npm.

### 1. Python environment

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

PyTorch is not pinned in `requirements.txt`; install the build that matches your hardware first (CPU, CUDA or ROCm). Example for ROCm 6.x on an AMD MI300X:

```bash
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/rocm6.0
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
```

Then install the service stack and copy the configuration template:

```bash
pip install -r requirements.txt
cp .env.example .env              # edit as needed
```

Optional: `ATTN_IMPL=flash_attention_2` requires a matching FlashAttention 2 build for your GPU (`gfx942` for MI300X, `gfx90a` for MI250X). The default `eager` works everywhere.

### 2. Documents and index

```bash
mkdir -p data/docs
cp /path/to/policies/*.pdf data/docs/
python scripts/build_index.py     # downloads bge-base-en-v1.5 and writes data/index/
```

### 3. Run the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# or multiple workers; each loads its own copy of the embedder and generator
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 4
```

### 4. Frontend

For development, in a second terminal:

```bash
cd frontend
npm ci
npm run dev          # Vite on :5173, proxies /api to localhost:8000
```

For a single-service deployment, build the frontend (`npm ci && npm run build`) and the backend serves `frontend/dist` at `http://127.0.0.1:8000/` when it exists.

## Configuration

All settings are environment variables, read at import time in `app/main.py` (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GENERATOR_MODEL` | `Gautamo1/mistral-7b-rag-reader` | Hugging Face generator id |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Sentence-transformers embedding model |
| `DEVICE_MAP` / `TORCH_DTYPE` | `auto` / `bfloat16` | Model placement and dtype |
| `ATTN_IMPL` | `eager` | `eager` or `flash_attention_2` |
| `COMPILE_MODEL` | `true` | Enable `torch.compile` (set `false` if ROCm compilation fails) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `64` | Word chunking parameters |
| `TOP_K` | `8` | Default retrieved chunks per question |
| `INDEX_PATH` / `CHUNKS_PATH` | `data/index/faiss.index`, `data/index/chunks.json` | Persisted index and chunk metadata |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | Used by helper scripts; loopback by default |
| `MAX_NEW_TOKENS` / `TEMPERATURE` / `DO_SAMPLE` | `512` / `0.1` / `false` | Generation settings |
| `MAX_DOWNLOAD_BYTES` | `26214400` (25 MiB) | Max `/query` download size |
| `MAX_UPLOAD_BYTES` | `26214400` (25 MiB) | Max `/ingest` and `/query-file` upload size |
| `MAX_DOWNLOAD_REDIRECTS` | `5` | Max redirects per `/query` download |
| `ALLOWED_DOWNLOAD_HOSTS` | unset | Comma-separated host allowlist for `/query` downloads |
| `ALLOW_UNRESTRICTED_DOWNLOAD` | `false` | Explicit opt-in to unrestricted public `/query` downloads |

## API

### `GET /health`

```json
{ "status": "ok", "generator_loaded": true }
```

`generator_loaded` reports whether the lifespan started the models.

### `GET /index/stats`

```json
{ "total_chunks": 1432, "sources": ["hr_policy_2024.pdf"], "index_exists": true }
```

### `POST /query`

Downloads a document from a URL, indexes it temporarily in memory, and answers one or more questions about **that document**. Remote fetching must be enabled first (`ALLOWED_DOWNLOAD_HOSTS`, or `ALLOW_UNRESTRICTED_DOWNLOAD=true`), otherwise it returns `403`. Prefer `/query-file` for local uploads.

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.org/policies/hr_policy_2024.pdf",
    "questions": ["What is the remote work policy for contractors?"],
    "top_k": 8
  }'
```

```json
{
  "url": "https://example.org/policies/hr_policy_2024.pdf",
  "filename": "document.pdf",
  "total_chunks_indexed": 42,
  "results": [
    {
      "question": "What is the remote work policy for contractors?",
      "answer": "According to the document, contractors may work remotely ...",
      "sources": ["document.pdf"]
    }
  ]
}
```

`top_k` is optional and restricted to `1`–`20`. For a small set of structured policy questions (certificate number, policy holder, dates, premium and similar), the endpoint first tries targeted regex extraction over the document text before falling back to retrieval + generation.

### `POST /ingest`

Upload one or more documents as multipart `files`, save them under `data/docs/`, rebuild the index over that directory and persist it.

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "files=@hr_policy_2024.pdf" \
  -F "files=@it_security.docx"
```

Returns `{"message": "Index rebuilt", "total_chunks": N}`.

### `POST /query-file`

Upload a single document directly (no URL fetch) and ask questions about it. `questions` is a JSON array string in a multipart form field.

```bash
curl -X POST http://127.0.0.1:8000/query-file \
  -F "file=@certificate.pdf" \
  -F 'questions=["What is Certificate No.", "Whose policy is this"]'
```

## Testing

The test suite replaces model loading and FAISS with stubs and needs only the lightweight requirements.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Recorded local result (Python 3.12): **81 passed** in ~3.4 s.

| Test file | Coverage |
| --- | --- |
| `tests/test_security.py` | SSRF/IP classification, default-disabled remote download policy, filename sanitisation, size-limited writes |
| `tests/test_api_endpoints.py` | Blocked URL schemes/targets, default-disabled `/query` remote fetch, traversal and unsupported uploads, HTML rejection, upload size cap, invalid question payloads, sanitised response filename |
| `tests/test_retriever.py` | FAISS result-index alignment with chunk order before BM25 fusion, keyword/semantic weighting, empty index (FAISS and model stubbed; NumPy from `requirements-dev.txt`) |

Frontend:

```bash
cd frontend
npm ci
npm run build
npm audit --omit=dev
```

The production build passes and `npm audit --omit=dev` reports **0 vulnerabilities** in runtime dependencies. There is no frontend unit test suite. The dev-only toolchain still reports 2 advisories in `esbuild`/`vite` 5.x (1 moderate, 1 critical), so a plain `npm audit` exits non-zero; resolving them requires a breaking Vite major upgrade.

**Not covered by the automated tests:** loading and running torch/transformers/sentence-transformers/FAISS, real model downloads, the Mistral answer path, real PDF/DOCX extraction on arbitrary documents, and answer quality. The ML stack was not installed when these tests were run; it is the heaviest part of the project and should be treated as requiring a machine with the right accelerator and enough memory for a 7B model.

## Limitations and scalability notes

- **No authentication, rate limiting or per-user isolation.** Intended for loopback or a trusted proxy.
- **The persisted index is a single in-process FAISS flat index.** There is no sharding, incremental per-file update, or vector-database layer. `/ingest` re-embeds every supported file in `data/docs/`; with a large corpus that becomes a long blocking operation.
- **BM25 is recomputed in Python over all chunks on every query** (`_bm25_scores` rebuilds the tokenised corpus and document frequencies per call). It is simple and dependency-free, but cost grows linearly with corpus size; a production system would precompute an inverted index and document frequencies.
- **One embedder and one generator per worker process.** Running several uvicorn workers multiplies GPU/CPU memory by the number of workers; there is no shared model server. Requests are handled synchronously inside async endpoints, so a slow generation blocks that worker's event loop.
- **Index rebuilds and uploads are not transactional.** A failed rebuild can leave the persisted index at its previous state, and there is no locking against concurrent `/ingest` calls.
- **Startup requires the full ML stack.** Constructing the app imports `torch`, `transformers`, `sentence_transformers` and `faiss`; a missing dependency or model download failure prevents startup rather than degrading to retrieval-only mode.
- **Extraction is format-dependent.** Scanned/image-only PDFs return no text, and table layout is not preserved; encrypted or malformed PDFs fail ingestion.
- **No answer citations beyond the source filenames** and no confidence score; the reader can still produce a plausible but incorrect sentence when the top-k context is ambiguous.
- **Frontend dependencies:** Vite 5 / esbuild dev advisories remain until a planned major upgrade.

## Future improvements

- Precomputed BM25 statistics (inverted index, cached document frequencies) and incremental index updates instead of full rebuilds.
- A dedicated model-serving process or batching queue so API workers stay responsive and models are loaded once per host.
- Better document parsing for tables and OCR for scanned PDFs, with per-format tests against real fixtures.
- Chunk-level source citations in answers and an offline evaluation set for retrieval recall and answer accuracy.
- Upgrade the Vite toolchain and add frontend tests.
- Optional authentication and per-user document namespaces for multi-user deployments.

## License

MIT — see [`LICENSE`](LICENSE).
