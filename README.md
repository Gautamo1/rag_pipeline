# Policy RAG Pipeline
**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) — case studies, architecture diagrams and verification notes.

FastAPI service + React UI for Retrieval-Augmented Generation over policy documents.

- **Generator:** `Gautamo1/mistral-7b-rag-reader` (Mistral-7B fine-tune)
- **Retriever:** `BAAI/bge-base-en-v1.5` embeddings + FAISS (hybrid with BM25 scoring)
- **Target hardware:** AMD MI300X / 192 GB HBM3 (ROCm), or CPU/GPU for development

> **Verification status:** the web/security layer (FastAPI routes, URL/upload guards, React build) is covered by automated tests in this repo. The ML stack (torch, transformers, sentence-transformers, FAISS, model downloads and answer quality) was **not executed** in the remediation environment (no ROCm GPU / model weights available), so the GPU setup and model outputs remain unverified here. See [Testing](#testing).

## Security model and limits

- **No authentication or per-user isolation.** Anyone who can reach the API can upload documents (persisted under `data/docs/`) and trigger model inference. Bind to loopback (`API_HOST=127.0.0.1`, the `.env.example` default) or place it behind an authenticating proxy/firewall. Do not expose it publicly as-is.
- **`/query` remote URL downloads are disabled by default.** Unrestricted remote fetching requires an explicit opt-in (`ALLOW_UNRESTRICTED_DOWNLOAD=true`); the recommended mode is a host allowlist (`ALLOWED_DOWNLOAD_HOSTS=...`). When enabled, downloads are SSRF-guarded: only `http://` and `https://` URLs without embedded credentials are accepted; hostnames must resolve exclusively to globally routable IP addresses (loopback, private, link-local/cloud-metadata, CGNAT, multicast and reserved ranges are rejected); redirects are followed manually with each hop re-validated; responses are capped at `MAX_DOWNLOAD_BYTES` (default 25 MiB).
  - Residual risk: even with the guard, DNS is resolved immediately before the request, so a hostile resolver could rebind between validation and connect. Prefer `ALLOWED_DOWNLOAD_HOSTS` and/or egress filtering; leave `ALLOW_UNRESTRICTED_DOWNLOAD=false` unless you accept that risk.
- **Uploads are validated.** `/ingest` and `/query-file` accept only `.pdf`, `.docx`, `.doc`, `.txt`, `.md`; filenames are reduced to a safe basename (no path traversal); `/ingest` stores files directly under `data/docs/`; uploads are capped at `MAX_UPLOAD_BYTES` (default 25 MiB). HTML disguised as a document is rejected.
- **Static frontend mount is conditional.** The API imports and runs even before `frontend/dist` is built; the SPA is served from `frontend/dist` when present.
- `.env` is gitignored; `.env.example` documents all settings and contains no secrets.

## Project layout

```
rag_pipeline/
├── app/
│   ├── main.py          # FastAPI app, /query, /query-file, /ingest, /health, /index/stats
│   ├── security.py      # URL SSRF guard, upload filename sanitizer, size-limited writer
│   ├── ingestion.py     # PDF/DOCX/TXT/MD -> cleaned text chunks
│   ├── retriever.py     # shared bge-base embeddings + FAISS-GPU/CPU hybrid retrieval
│   └── generator.py     # Mistral-7B reader (FlashAttn2 optional, torch.compile optional)
├── scripts/build_index.py
├── tests/               # pytest suite (security + API + retrieval scoring; no GPU models required)
├── frontend/            # React + Vite UI
├── requirements.txt     # full service stack (CPU/ROCm setup)
├── requirements-dev.txt # lightweight test/CI stack (no torch/transformers)
└── .env.example
```

## Setup on AMD MI300X / ROCm

### 1. Create a virtual environment and install ROCm PyTorch

Do this inside the virtual environment you will run the app from — later steps install into it.

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

Install PyTorch matching your ROCm version (check with `rocminfo | grep ROCm`). Do **not** reinstall torch from `requirements.txt` - it assumes a pre-installed ROCm build.

```bash
# Example for ROCm 6.x; adjust to your installed ROCm version
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/rocm6.0
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
```

### 2. Optional: Flash Attention 2

Only needed if you set `ATTN_IMPL=flash_attention_2`. The default `.env.example` uses `eager`, which works everywhere. Install it into the same active venv.

```bash
pip install packaging ninja
git clone https://github.com/ROCmSoftwarePlatform/flash-attention
cd flash-attention
GPU_ARCHS=gfx942 pip install -e . --no-build-isolation   # gfx942 = MI300X; gfx90a = MI250X
cd ..
```

### 3. Install Python dependencies

```bash
# with the same venv activated
pip install -r requirements.txt   # includes the ML stack; faiss-cpu works for retrieval
cp .env.example .env              # edit as needed
```

### 4. Add documents and build the index

```bash
mkdir -p data/docs
cp /path/to/policies/*.pdf data/docs/
python scripts/build_index.py     # downloads bge-base-en-v1.5 and writes data/index/
```

### 5. Run the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# or multiple workers (each loads its own model copy; ~14 GB VRAM per worker on GPU)
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 4
```

For the bundled UI in production, build the frontend (`cd frontend && npm ci && npm run build`) and the backend serves it at `http://127.0.0.1:8000/` when `frontend/dist` exists. For development, run `npm run dev` in `frontend/` (Vite proxies `/api` to `localhost:8000`).

A systemd unit example is included in `rag-api.service`.

## Configuration (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GENERATOR_MODEL` | `Gautamo1/mistral-7b-rag-reader` | Hugging Face generator id |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Sentence-transformers embedding model |
| `DEVICE_MAP` / `TORCH_DTYPE` | `auto` / `bfloat16` | Model placement and dtype |
| `ATTN_IMPL` | `eager` | `eager` or `flash_attention_2` |
| `COMPILE_MODEL` | `true` | Enable `torch.compile` (set `false` if ROCm compile fails) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `64` | Word chunking parameters |
| `TOP_K` | `8` | Default retrieved chunks per question |
| `INDEX_PATH` / `CHUNKS_PATH` | `data/index/...` | Index and chunk metadata paths |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | API bind address (loopback by default) |
| `MAX_NEW_TOKENS` / `TEMPERATURE` / `DO_SAMPLE` | `512` / `0.1` / `false` | Generation settings |
| `MAX_DOWNLOAD_BYTES` | `26214400` | Max `/query` download size in bytes |
| `MAX_UPLOAD_BYTES` | `26214400` | Max `/ingest` and `/query-file` upload size in bytes |
| `MAX_DOWNLOAD_REDIRECTS` | `5` | Max redirects per `/query` download |
| `ALLOWED_DOWNLOAD_HOSTS` | unset | Comma-separated host allowlist for `/query` downloads (enables restricted remote fetch) |
| `ALLOW_UNRESTRICTED_DOWNLOAD` | `false` | Explicit opt-in to unrestricted public `/query` downloads; leave `false` to keep remote fetch disabled unless an allowlist is set |

## API endpoints

### `GET /health`

```json
{ "status": "ok", "generator_loaded": false }
```

(`generator_loaded` reflects whether the lifespan started the models.)

### `GET /index/stats`

```json
{ "total_chunks": 1432, "sources": ["hr_policy_2024.pdf"], "index_exists": true }
```

### `POST /query`

Downloads a document from a public URL, indexes it temporarily in memory, and answers one or more questions about **that document**. The request body is **not** the persisted index. Remote fetching is disabled by default: set `ALLOWED_DOWNLOAD_HOSTS` (restricted) or `ALLOW_UNRESTRICTED_DOWNLOAD=true` (explicit opt-in) before calling this endpoint; otherwise it returns `403`. Prefer `/query-file` for local uploads.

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

`url` must be http(s), pass the remote-download policy (allowlist configured or explicit opt-in), and resolve only to public IP addresses (see security model). `top_k` is optional (`1`–`20`).

### `POST /ingest`

Upload one or more documents, save them under `data/docs/`, rebuild and persist the FAISS index.

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "files=@hr_policy_2024.pdf" \
  -F "files=@it_security.docx"
```

Returns `{"message": "Index rebuilt", "total_chunks": N}`.

### `POST /query-file`

Upload a single document directly (no URL fetch) and answer questions about it. `questions` must be a JSON array string in a multipart form field.

```bash
curl -X POST http://127.0.0.1:8000/query-file \
  -F "file=@certificate.pdf" \
  -F 'questions=["What is Certificate No.", "Whose policy is this"]'
```

Note: earlier versions declared `questions` as a query parameter rather than a form field, so the documented multipart request returned `400`; this is fixed and covered by tests.

## Testing

The test suite mocks/skips model loading and does not require torch, transformers, FAISS or a GPU.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Current verified result in the remediation environment: **81 passed** - `tests/test_security.py` (SSRF/IP classification, default-disabled remote download policy, filename sanitization, size-limited writes), `tests/test_api_endpoints.py` (blocked URL schemes/targets, default-disabled `/query` remote fetch, traversal/unsupported uploads, HTML rejection, upload size cap, invalid question payloads, sanitized response filename), and `tests/test_retriever.py` (FAISS result-index alignment with chunk order before BM25 score fusion, keyword/semantic weighting, empty index; FAISS/model stubbed, NumPy from `requirements-dev.txt`).

Frontend:

```bash
cd frontend
npm ci
npm run build
npm audit --omit=dev
```

The frontend production build passes and `npm audit --omit=dev` reports **0 vulnerabilities** in runtime dependencies. No frontend test suite exists in this repository. The dev-only toolchain still reports 2 advisories in `esbuild`/`vite` 5.x (1 moderate, 1 critical, dev-only), so a plain `npm audit` exits non-zero; fixing them requires a breaking Vite 5 to 8 major upgrade, which was deliberately not performed in this remediation pass.

## Performance notes (MI300X)

| Setting | Value | Reason |
| --- | --- | --- |
| `TORCH_DTYPE` | `bfloat16` | Native BF16 on MI300X |
| `COMPILE_MODEL` | `true` | Throughput boost via `torch.compile`; disable if compilation errors |
| `ATTN_IMPL` | `flash_attention_2` | Faster prefill when FlashAttention 2 is installed |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Shared per-process embedding model (loaded once) |
| Workers | up to 10 on 192 GB | Each worker loads its own generator copy (~14 GB) |

Tuning `TOP_K`: `5` for narrow factual questions, `8` default, `12` for broad/multi-part questions; beyond ~15 the context window fills and answers may lose focus.
