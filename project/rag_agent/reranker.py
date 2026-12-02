"""Lazy, CPU-only ONNX cross-encoder. No network access or chat-model calls."""
import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter


@dataclass
class ScoringResult:
    scores: list[float]
    diagnostics: dict


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class LocalOnnxReranker:
    """共享本地 ONNX 会话并串行推理。
    
    长文按重叠窗口取最高得分，用于候选排序。"""

    def __init__(self, model_path, *, model_id, revision, model_file, model_sha256,
                 batch_size=2, threads=2, max_length=512, query_max_tokens=128, overlap=64, cache_max_entries=32):
        if not 0 < batch_size or not 0 < threads or not 0 < query_max_tokens < max_length - 8:
            raise ValueError("Invalid reranker batch/thread/token settings")
        if not 0 <= overlap < max_length - query_max_tokens - 8:
            raise ValueError("Reranker overlap leaves no room for the passage")
        if isinstance(cache_max_entries, bool) or not isinstance(cache_max_entries, int) or cache_max_entries < 0:
            raise ValueError("Reranker cache size must be a nonnegative integer")
        self.model_path = Path(model_path)
        self.model_id, self.revision = model_id, revision
        self.model_file, self.model_sha256 = model_file, model_sha256
        self.batch_size, self.threads = batch_size, threads
        self.max_length, self.query_max_tokens, self.overlap = max_length, query_max_tokens, overlap
        self._lock = Lock()
        self._session = self._tokenizer = None
        self._load_error = None
        self.cache_max_entries = cache_max_entries
        self._score_cache = OrderedDict()

    def _cache_key(self, query, documents):
        # 量化评分受批次组成影响，按整组有序候选缓存。
        value = {"model_id": self.model_id, "revision": self.revision, "weights": self.model_sha256,
                 "batch_size": self.batch_size, "threads": self.threads, "max_length": self.max_length,
                 "query_max_tokens": self.query_max_tokens, "overlap": self.overlap,
                 "window_policy": "max_explicit_window_v1", "query": query, "documents": documents}
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    def clear_score_cache(self):
        """Explicit benchmark/reset helper; no persisted data or model session is removed."""
        with self._lock:
            self._score_cache.clear()

    def _load(self):
        if self._session is not None:
            return 0.0
        if self._load_error:
            raise RuntimeError(self._load_error)
        started = perf_counter()
        try:
            manifest = json.loads((self.model_path / "model_manifest.json").read_text(encoding="utf-8"))
            if manifest.get("model_id") != self.model_id or manifest.get("revision") != self.revision:
                raise ValueError("Reranker model manifest does not match the configured revision")
            required = {self.model_file, "tokenizer.json", "config.json", "tokenizer_config.json", "special_tokens_map.json"}
            files = manifest.get("files_sha256", {})
            if not required <= set(files) or files[self.model_file] != self.model_sha256:
                raise ValueError("Reranker model manifest is incomplete")
            for name in sorted(required):
                if sha256_file(self.model_path / name) != files[name]:
                    raise ValueError(f"Reranker checksum mismatch: {name}")
            import onnxruntime as ort
            from tokenizers import Tokenizer
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_mem_pattern = False
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = ort.InferenceSession(str(self.model_path / self.model_file), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(str(self.model_path / "tokenizer.json"))
            tokenizer.no_padding()
            tokenizer.no_truncation()
            self._input_names = {item.name for item in session.get_inputs()}
            if not {"input_ids", "attention_mask"} <= self._input_names:
                raise ValueError("Unexpected cross-encoder ONNX input schema")
            model_config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
            self._pad_id = int(model_config.get("pad_token_id", 1))
            self._tokenizer, self._session = tokenizer, session
        except Exception as exc:
            self._load_error = f"Local reranker unavailable ({type(exc).__name__}): {exc}. Run project/scripts/prepare_reranker.py --download."
            raise RuntimeError(self._load_error) from exc
        return perf_counter() - started

    def _encode(self, query, documents):
        # 为文档保留输入空间。
        tokenizer = self._tokenizer
        tokenizer.no_truncation()
        query_encoding = tokenizer.encode(query, add_special_tokens=False)
        query_truncated = len(query_encoding.ids) > self.query_max_tokens
        if query_truncated:
            query_encoding.truncate(self.query_max_tokens)
        budget = self.max_length - len(query_encoding.ids) - tokenizer.num_special_tokens_to_add(is_pair=True)
        # 显式切窗后交给后处理，避免再次截断。
        main_encodings = tokenizer.encode_batch(documents, add_special_tokens=False)
        windows, owners = [], []
        for index, encoding in enumerate(main_encodings):
            encoding.truncate(budget, stride=self.overlap)
            for window in [encoding, *encoding.overflowing]:
                pair = tokenizer.post_process(query_encoding, window, add_special_tokens=True)
                if len(pair.ids) > self.max_length:
                    raise ValueError("Explicit reranker window exceeds the model token budget")
                windows.append(pair)
                owners.append(index)
        return windows, owners, query_truncated

    def score(self, query, documents):
        documents = list(documents)
        if not documents:
            return ScoringResult([], {"status": "skipped_empty", "window_count": 0})
        if not isinstance(query, str) or not query.strip() or any(not isinstance(doc, str) for doc in documents):
            raise ValueError("Reranker requires a nonempty query and string documents")
        queued = perf_counter()
        with self._lock:
            waited = perf_counter() - queued
            started = perf_counter()
            cache_key = self._cache_key(query, documents) if self.cache_max_entries else None
            cached = self._score_cache.get(cache_key) if cache_key else None
            lookup_seconds = perf_counter() - started
            if cached is not None:
                self._score_cache.move_to_end(cache_key)
                scores, previous = cached
                elapsed = perf_counter() - started
                diagnostics = dict(previous, cache_hit=True, cache_status="hit", load_seconds=0.0,
                    queue_wait_seconds=waited, cache_lookup_seconds=lookup_seconds,
                    tokenization_seconds=0.0, input_packing_seconds=0.0, inference_seconds=0.0,
                    processing_seconds=elapsed, total_seconds=waited + elapsed, cache_entries=len(self._score_cache))
                return ScoringResult(list(scores), diagnostics)
            load_seconds = self._load()
            import numpy as np
            tokenized_at = perf_counter()
            windows, owners, query_truncated = self._encode(query, documents)
            tokenization_seconds = perf_counter() - tokenized_at
            scores = [-math.inf] * len(documents)
            packing_seconds = inference_seconds = 0.0
            for offset in range(0, len(windows), self.batch_size):
                packed_at = perf_counter()
                batch = windows[offset:offset + self.batch_size]
                length = max(len(encoding.ids) for encoding in batch)
                ids = np.full((len(batch), length), self._pad_id, dtype=np.int64)
                mask = np.zeros_like(ids)
                types = np.zeros_like(ids)
                for row, encoding in enumerate(batch):
                    size = len(encoding.ids)
                    ids[row, :size] = encoding.ids
                    mask[row, :size] = encoding.attention_mask
                    types[row, :size] = encoding.type_ids
                feeds = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self._input_names:
                    feeds["token_type_ids"] = types
                packing_seconds += perf_counter() - packed_at
                inference_at = perf_counter()
                logits = np.asarray(self._session.run(None, feeds)[0])
                inference_seconds += perf_counter() - inference_at
                if logits.shape not in {(len(batch), 1), (len(batch),)}:
                    raise ValueError(f"Unexpected single-label cross-encoder output: {logits.shape}")
                for row, value in enumerate(logits.reshape(-1)):
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError("Non-finite cross-encoder score")
                    owner = owners[offset + row]
                    scores[owner] = max(scores[owner], value)
            elapsed = perf_counter() - started
            diagnostics = {"status": "ok", "model_id": self.model_id, "revision": self.revision,
                "format": "ONNX INT8", "provider": "CPUExecutionProvider", "batch_size": self.batch_size,
                "threads": self.threads, "cache_hit": False, "cache_status": "miss" if cache_key else "disabled",
                "cache_max_entries": self.cache_max_entries, "cache_lookup_seconds": lookup_seconds,
                "max_length": self.max_length, "window_overlap": self.overlap, "passage_score": "max_window_logit",
                "query_truncated": query_truncated, "document_count": len(documents), "window_count": len(windows),
                "windowed_document_count": sum(owners.count(index) > 1 for index in range(len(documents))),
                "load_seconds": load_seconds, "queue_wait_seconds": waited,
                "tokenization_seconds": tokenization_seconds, "input_packing_seconds": packing_seconds,
                "inference_seconds": inference_seconds,
                "processing_seconds": elapsed - load_seconds, "total_seconds": waited + elapsed}
            if cache_key:
                self._score_cache[cache_key] = (tuple(scores), dict(diagnostics))
                while len(self._score_cache) > self.cache_max_entries:
                    self._score_cache.popitem(last=False)
            diagnostics["cache_entries"] = len(self._score_cache)
            return ScoringResult(scores, diagnostics)


@lru_cache(maxsize=1)
def _shared_reranker(**settings):
    return LocalOnnxReranker(**settings)


def configured_reranker(project_config):
    """Creating this object does not load weights or download anything."""
    if not project_config.RERANK_ENABLED:
        return None
    return _shared_reranker(model_path=project_config.RERANK_MODEL_PATH, model_id=project_config.RERANK_MODEL_ID,
        revision=project_config.RERANK_MODEL_REVISION, model_file=project_config.RERANK_MODEL_FILE,
        model_sha256=project_config.RERANK_MODEL_SHA256, batch_size=project_config.RERANK_BATCH_SIZE,
        threads=project_config.RERANK_THREADS, max_length=project_config.RERANK_MAX_LENGTH,
        query_max_tokens=project_config.RERANK_QUERY_MAX_TOKENS, overlap=project_config.RERANK_WINDOW_OVERLAP,
        cache_max_entries=project_config.RERANK_CACHE_MAX_ENTRIES)
