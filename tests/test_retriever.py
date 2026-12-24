"""Tests for retrieval score fusion with FAISS/model heavy imports stubbed."""
import importlib
import sys
import types

import numpy as np
import pytest


@pytest.fixture
def retriever_module(monkeypatch):
    fake_faiss = types.ModuleType("faiss")

    class FakeIndexFlatIP:
        pass

    fake_faiss.IndexFlatIP = FakeIndexFlatIP
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = object
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.delitem(sys.modules, "app.retriever", raising=False)

    module = importlib.import_module("app.retriever")
    monkeypatch.setitem(sys.modules, "app.retriever", module)
    monkeypatch.setattr(module, "_MODEL_CACHE", {})
    yield module
    sys.modules.pop("app.retriever", None)


class _FakeModel:
    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 3), dtype=np.float32)


def _chunks():
    return [
        {"text": "expense policy meals travel", "source": "expense.md", "chunk_id": 0},
        {"text": "paid leave policy annual leave", "source": "leave.md", "chunk_id": 1},
        {"text": "security policy lost device", "source": "security.md", "chunk_id": 2},
    ]


def test_retrieve_aligns_faiss_scores_to_chunk_indices(retriever_module):
    class FakeIndex:
        ntotal = 3

        def search(self, query_embeddings, k):
            assert k == 3
            # FAISS returns distances sorted by score plus their chunk indices.
            # Chunk 2 is the best semantic match, chunk 0 is second.
            distances = np.array([[0.9, 0.5, 0.1]], dtype=np.float32)
            indices = np.array([[2, 0, 1]], dtype=np.int64)
            return distances, indices

    retriever_module._MODEL_CACHE["fake"] = _FakeModel()
    retriever = retriever_module.Retriever(model_name="fake", alpha=0.6)
    retriever.index = FakeIndex()
    retriever.chunks = _chunks()

    # Query token is absent from every chunk so BM25 is all zeros and the
    # ranking is decided purely by the aligned semantic scores.
    hits = retriever.retrieve("zzzznomatch", top_k=1)

    assert len(hits) == 1
    assert hits[0]["source"] == "security.md"
    assert hits[0]["chunk_id"] == 2
    assert hits[0]["score"] == pytest.approx(0.6)


def test_retrieve_fuses_aligned_semantic_and_keyword_scores(retriever_module):
    class FakeIndex:
        ntotal = 3

        def search(self, query_embeddings, k):
            distances = np.array([[0.8, 0.7, 0.2]], dtype=np.float32)
            indices = np.array([[2, 1, 0]], dtype=np.int64)
            return distances, indices

    retriever_module._MODEL_CACHE["fake"] = _FakeModel()
    retriever = retriever_module.Retriever(model_name="fake", alpha=0.4)
    retriever.index = FakeIndex()
    retriever.chunks = _chunks()

    # "expense" is a strong BM25 match for chunk 0, whose aligned semantic
    # score is the weakest (0.2 -> normalised 0.0). Keyword weight 0.6 lifts it
    # above chunk 2 (semantic 0.8 -> 1.0, no keyword match): 0.6 vs 0.4.
    hits = retriever.retrieve("expense", top_k=1)
    assert hits[0]["source"] == "expense.md"
    assert hits[0]["score"] == pytest.approx(0.6)


def test_retrieve_returns_empty_list_for_empty_index(retriever_module):
    class EmptyIndex:
        ntotal = 0

        def search(self, *args, **kwargs):
            raise AssertionError("empty index should not be searched")

    retriever_module._MODEL_CACHE["fake"] = _FakeModel()
    retriever = retriever_module.Retriever(model_name="fake")
    retriever.index = EmptyIndex()
    retriever.chunks = []

    assert retriever.retrieve("anything") == []
