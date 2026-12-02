"""Per-search embedding timings; ContextVar prevents mixing parallel Agent calls."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from langchain_core.embeddings import Embeddings
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

_current_timings = ContextVar("retrieval_embedding_timings", default=None)


@contextmanager
def measure_query_embeddings():
    timings = {}
    token = _current_timings.set(timings)
    try:
        yield timings
    finally:
        _current_timings.reset(token)


def _query(inner, text, stage):
    started = perf_counter()
    try:
        return inner.embed_query(text)
    finally:
        timings = _current_timings.get()
        if timings is not None:
            timings[stage] = timings.get(stage, 0.0) + perf_counter() - started


class TimedDenseEmbeddings(Embeddings):
    def __init__(self, inner):
        self.inner = inner

    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return _query(self.inner, text, "dense_query_seconds")


class TimedSparseEmbeddings(SparseEmbeddings):
    def __init__(self, inner):
        self.inner = inner

    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return _query(self.inner, text, "sparse_query_seconds")
