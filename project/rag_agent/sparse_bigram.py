"""中文二元组 BM25，保留完整的英文和数字词项。

文档端使用固定长度基准归一化，查询端使用实时 IDF；统计以 JSON 持久化。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
ASCII_RUN = re.compile(r"[0-9a-zA-Z]")
KEEP = set("-_.~+/")
K1 = 1.2
B = 0.75
STATS_VERSION = 2
TOKENIZER_VERSION = "cjk_bigram_ascii_v1"
TERM_INDEX_VERSION = "blake2b32_v1"
NORMALIZATION = "fixed_reference_v1"
DEFAULT_REFERENCE_AVGDL = 128.0

_INDEX_CACHE: dict[str, int] = {}


def _term_index(token: str) -> int:
    """Stable 32-bit sparse dimension for a term (Python's hash is salted)."""
    cached = _INDEX_CACHE.get(token)
    if cached is None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        cached = int.from_bytes(digest, "big")
        _INDEX_CACHE[token] = cached
    return cached


def tokenize(text: str) -> list[str]:
    """CJK bigrams plus whole ASCII/digit runs; punctuation and spaces split."""
    text = text.lower()
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if CJK.match(ch):
            j = i
            while j < n and CJK.match(text[j]):
                j += 1
            run = text[i:j]
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[k:k + 2] for k in range(len(run) - 1))
            i = j
        elif ASCII_RUN.match(ch):
            j = i
            while j < n and (ASCII_RUN.match(text[j]) or text[j] in KEEP):
                j += 1
            tokens.append(text[i:j])
            i = j
        else:
            i += 1
    return tokens


def build_stats(texts, k1: float = K1, b: float = B, *, reference_avgdl=None) -> dict:
    """Corpus statistics: document count, average length and per-term document frequency."""
    n_docs = 0
    total_len = 0
    df: Counter = Counter()
    for text in texts:
        tokens = tokenize(text)
        n_docs += 1
        total_len += len(tokens)
        df.update(set(tokens))
    average = (total_len / n_docs) if n_docs else 0.0
    reference = reference_avgdl if reference_avgdl is not None else average or DEFAULT_REFERENCE_AVGDL
    return normalize_stats({
        "version": STATS_VERSION,
        "n_docs": n_docs,
        "avgdl": average,
        "total_length": total_len,
        "reference_avgdl": reference,
        "tokenizer_version": TOKENIZER_VERSION,
        "term_index_version": TERM_INDEX_VERSION,
        "normalization": NORMALIZATION,
        "k1": k1,
        "b": b,
        "df": dict(df),
    })


def normalize_stats(stats):
    """校验统计并兼容 v1，沿用既有向量的长度基准。"""
    version = stats.get("version")
    if version not in (1, STATS_VERSION):
        raise ValueError(f"Unsupported sparse statistics version: {version}")
    n = stats.get("n_docs")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("Sparse n_docs must be a non-negative integer")
    avg = float(stats.get("avgdl", 0))
    reference = float(stats.get("reference_avgdl", avg or DEFAULT_REFERENCE_AVGDL))
    k1, b = float(stats.get("k1", K1)), float(stats.get("b", B))
    if not all(math.isfinite(v) for v in (avg, reference, k1, b)) or avg < 0 or reference <= 0 or k1 <= 0 or not 0 <= b <= 1:
        raise ValueError("Invalid sparse normalization parameters")
    raw_total = stats.get("total_length", avg * n)
    total = round(float(raw_total))
    if total < 0 or not math.isclose(float(raw_total), total, abs_tol=1e-6):
        raise ValueError("Sparse total length must be a non-negative integer")
    if not math.isclose(avg * n, total, abs_tol=1e-6) or (n == 0 and (avg != 0 or total != 0)):
        raise ValueError("Sparse average/count/total length are inconsistent")
    df = stats.get("df")
    if not isinstance(df, dict) or any(not isinstance(t, str) or not t or isinstance(v, bool)
            or not isinstance(v, int) or not 1 <= v <= n for t, v in df.items()):
        raise ValueError("Invalid sparse document frequencies")
    if version == STATS_VERSION and any(stats.get(key) != expected for key, expected in (
            ("tokenizer_version", TOKENIZER_VERSION), ("term_index_version", TERM_INDEX_VERSION), ("normalization", NORMALIZATION))):
        raise ValueError("Sparse tokenizer/index/normalization version requires an explicit rebuild")
    return dict(version=STATS_VERSION, n_docs=n, avgdl=avg, total_length=total,
                reference_avgdl=reference, tokenizer_version=TOKENIZER_VERSION, term_index_version=TERM_INDEX_VERSION,
                normalization=NORMALIZATION, k1=k1, b=b, df=dict(df))


def save_stats(stats: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(stats, ensure_ascii=False, sort_keys=True, allow_nan=False)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def merge_stats(stats: dict, texts) -> dict:
    """Fold new documents into the df table without rewriting existing vectors."""
    stats = normalize_stats(stats)
    n_old = stats["n_docs"]
    total_old = stats["total_length"]
    df = Counter(stats["df"])
    n_new = 0
    total_new = 0
    for text in texts:
        tokens = tokenize(text)
        n_new += 1
        total_new += len(tokens)
        df.update(set(tokens))
    n_docs = n_old + n_new
    return normalize_stats({
        **stats,
        "n_docs": n_docs,
        "avgdl": ((total_old + total_new) / n_docs) if n_docs else 0.0,
        "total_length": total_old + total_new,
        "df": dict(df),
    })


def subtract_stats(stats: dict, texts) -> dict:
    """Remove the contribution of deleted chunks using the stored normalization reference."""
    stats = normalize_stats(stats)
    removed = build_stats(texts, k1=stats["k1"], b=stats["b"], reference_avgdl=stats["reference_avgdl"])
    n_docs = stats["n_docs"] - removed["n_docs"]
    total_length = stats["total_length"] - removed["total_length"]
    df = Counter(stats["df"])
    df.subtract(removed["df"])
    if n_docs < 0 or total_length < 0 or any(value < 0 for value in df.values()):
        raise ValueError("待删除子块的统计超出当前索引，无法安全扣减。")
    return normalize_stats({
        **stats,
        "n_docs": n_docs,
        "avgdl": total_length / n_docs if n_docs else 0.0,
        "total_length": total_length,
        "df": {term: value for term, value in df.items() if value},
    })


class BigramBm25Embeddings(SparseEmbeddings):
    """Sparse encoder implementing BM25 over CJK bigrams and ASCII runs."""

    def __init__(self, stats_path=None, stats: dict | None = None):
        if stats is None:
            if stats_path is None:
                raise ValueError("BigramBm25Embeddings needs stats or stats_path")
            path = Path(stats_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"Sparse statistics not found: {path}. Run the bigram rebuild first."
                )
            stats = json.loads(path.read_text(encoding="utf-8"))
        self.stats_path = Path(stats_path) if stats_path else None
        self._idf_cache: dict[str, float] = {}
        self.blocked_reason = ""
        self.install(stats)

    def state(self):
        return dict(self._state, df=dict(self.df))

    def install(self, stats):
        value = normalize_stats(stats)
        self._state = value
        self.n_docs, self.avgdl = value["n_docs"], value["avgdl"]
        self.reference_avgdl = value["reference_avgdl"]
        self.k1, self.b, self.df = value["k1"], value["b"], dict(value["df"])
        self._idf_cache.clear()

    def _idf(self, term: str) -> float:
        cached = self._idf_cache.get(term)
        if cached is None:
            df = self.df.get(term, 0)
            cached = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self._idf_cache[term] = cached
        return cached

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        vectors = []
        for text in texts:
            tokens = tokenize(text)
            if not tokens:
                vectors.append(SparseVector(indices=[], values=[]))
                continue
            counts = Counter(tokens)
            doc_len = len(tokens)
            norm = self.k1 * (1.0 - self.b + self.b * doc_len / self.reference_avgdl)
            pairs: dict[int, float] = {}
            for term, freq in counts.items():
                weight = (freq * (self.k1 + 1.0)) / (freq + norm)
                index = _term_index(term)
                pairs[index] = pairs.get(index, 0.0) + weight
            items = sorted(pairs.items())
            vectors.append(
                SparseVector(indices=[i for i, _ in items], values=[v for _, v in items])
            )
        return vectors

    def embed_query(self, text: str) -> SparseVector:
        if self.blocked_reason:
            raise RuntimeError("SPARSE_STATE_UNAVAILABLE: " + self.blocked_reason)
        terms: dict[int, float] = {}
        for term in tokenize(text):
            terms[_term_index(term)] = self._idf(term)
        items = sorted(terms.items())
        return SparseVector(indices=[i for i, _ in items], values=[v for _, v in items])

    def record_documents(self, texts, stats_path=None):
        """合并新增子块统计；指定 stats_path 时持久化。"""
        texts = list(texts)
        if not texts:
            return None
        merged = merge_stats(self.state(), texts)
        if stats_path:
            save_stats(merged, Path(stats_path))
        self.install(merged)
        return merged
