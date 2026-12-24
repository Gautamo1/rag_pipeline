import sys
import types

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def client():
    # Do not use the context manager: entering it would run the lifespan and
    # try to load the GPU embedding/generation models.
    return TestClient(main.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "generator_loaded": False}


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/policy.pdf",
        "http://127.0.0.1:9/secret.pdf",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/secret.pdf",
        "http://user:pass@example.com/policy.pdf",
    ],
)
def test_query_blocks_ssrf_targets(client, url):
    response = client.post(
        "/query",
        json={"url": url, "questions": ["What is the policy?"]},
    )
    assert response.status_code == 400
    assert "Blocked URL" in response.json()["detail"]


def test_query_rejects_empty_questions(client):
    response = client.post(
        "/query",
        json={"url": "https://example.com/policy.pdf", "questions": []},
    )
    assert response.status_code == 422


def test_query_blocks_remote_fetch_by_default(client, monkeypatch):
    monkeypatch.setattr(main, "ALLOWED_DOWNLOAD_HOSTS", None)
    monkeypatch.setattr(main, "ALLOW_UNRESTRICTED_DOWNLOAD", False)
    monkeypatch.setattr(
        main,
        "validate_public_url",
        lambda url, allowed_hosts=None: object(),
    )

    response = client.post(
        "/query",
        json={"url": "https://example.com/policy.pdf", "questions": ["What is this?"]},
    )
    assert response.status_code == 403
    assert "disabled by default" in response.json()["detail"]
    assert "ALLOWED_DOWNLOAD_HOSTS" in response.json()["detail"]


def _fake_ingestion_modules(monkeypatch):
    fake_ingestion = types.ModuleType("app.ingestion")
    fake_ingestion.ingest_directory = lambda *a, **k: [
        {"text": "hello world", "source": "evil.pdf", "chunk_id": 0}
    ]
    fake_ingestion.save_chunks = lambda *a, **k: None

    created = {}

    class FakeRetriever:
        def __init__(self, model_name=None):
            created["model_name"] = model_name
            self.saved = None

        def build_index(self, chunks):
            self.chunks = chunks

        def save(self, index_path, chunks_path):
            self.saved = (index_path, chunks_path)

    fake_retriever = types.ModuleType("app.retriever")
    fake_retriever.Retriever = FakeRetriever
    monkeypatch.setitem(sys.modules, "app.ingestion", fake_ingestion)
    monkeypatch.setitem(sys.modules, "app.retriever", fake_retriever)
    return created


@pytest.fixture
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(main, "INDEX_PATH", tmp_path / "index" / "faiss.index")
    monkeypatch.setattr(main, "CHUNKS_PATH", tmp_path / "index" / "chunks.json")
    monkeypatch.setattr(main, "state", main.AppState())
    return tmp_path


def test_ingest_rejects_unsupported_file_before_writing_any(client, isolated_paths, monkeypatch):
    _fake_ingestion_modules(monkeypatch)

    response = client.post(
        "/ingest",
        files=[
            ("files", ("valid.pdf", b"%PDF-1.4 fake", "application/pdf")),
            ("files", ("../../evil.exe", b"MZ", "application/octet-stream")),
        ],
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
    docs_dir = isolated_paths / "docs"
    assert not docs_dir.exists() or list(docs_dir.iterdir()) == []


def test_ingest_sanitizes_traversal_filename(client, isolated_paths, monkeypatch):
    _fake_ingestion_modules(monkeypatch)

    response = client.post(
        "/ingest",
        files=[("files", ("../../evil.pdf", b"%PDF-1.4 fake", "application/pdf"))],
    )
    assert response.status_code == 200
    assert response.json() == {"message": "Index rebuilt", "total_chunks": 1}

    stored = isolated_paths / "docs" / "evil.pdf"
    assert stored.read_bytes() == b"%PDF-1.4 fake"
    # Nothing escaped docs/.
    assert not (isolated_paths / "evil.pdf").exists()


def test_ingest_enforces_upload_size_limit(client, isolated_paths, monkeypatch):
    _fake_ingestion_modules(monkeypatch)
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 16)

    response = client.post(
        "/ingest",
        files=[("files", ("big.pdf", b"%PDF-1.4 " + b"x" * 100, "application/pdf"))],
    )
    assert response.status_code == 413
    docs_dir = isolated_paths / "docs"
    assert not docs_dir.exists() or list(docs_dir.iterdir()) == []


def test_query_file_rejects_unsupported_extension(client):
    response = client.post(
        "/query-file",
        files={"file": ("payload.exe", b"MZ", "application/octet-stream")},
        data={"questions": '["What is this?"]'},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_query_file_rejects_html_disguised_as_pdf(client):
    response = client.post(
        "/query-file",
        files={"file": ("page.pdf", b"<!DOCTYPE html><html><body>login</body></html>", "application/pdf")},
        data={"questions": '["What is this?"]'},
    )
    assert response.status_code == 400
    assert "HTML" in response.json()["detail"]


def test_query_file_enforces_size_limit(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 16)
    response = client.post(
        "/query-file",
        files={"file": ("big.pdf", b"%PDF-1.4 " + b"x" * 100, "application/pdf")},
        data={"questions": '["What is this?"]'},
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    "questions",
    [
        "",
        "not json",
        "{}",
        "[]",
        '["ok", 123]',
        "[" + ",".join('"q"' for _ in range(51)) + "]",
    ],
)
def test_query_file_rejects_invalid_questions(client, questions):
    response = client.post(
        "/query-file",
        files={"file": ("policy.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"questions": questions},
    )
    assert response.status_code == 400
    assert "questions must be a JSON array" in response.json()["detail"]


def test_query_file_uses_sanitized_filename_in_response(client, monkeypatch):
    class FakeRetriever:
        def retrieve(self, question, top_k=5):
            return []

    monkeypatch.setattr(main, "_build_temp_retriever", lambda path: (FakeRetriever(), [{"text": "hello world"}]))

    response = client.post(
        "/query-file",
        files={"file": ("C:\\fakepath\\My Policy.PDF", b"%PDF-1.4 fake", "application/pdf")},
        data={"questions": '["What is this?"]'},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "My Policy.PDF"
    assert body["url"] == "upload://My Policy.PDF"
    assert body["results"][0]["answer"] == "No relevant content found in the document."
