"""Scoped hybrid candidates, optional cross-encoder and transparent failure fallback."""
import logging
import math
from time import perf_counter
from qdrant_client.http import models as qmodels
from .retrieval_timing import measure_query_embeddings


def source_filter(scope):
    sources = scope.get("allowed_sources", [])
    if scope.get("needs_clarification") or ((scope.get("mode") == "document" or scope.get("scope_protocol")) and not sources):
        raise ValueError("SCOPE_UNRESOLVED: 检索范围尚未确定，请先澄清。")
    if not sources:
        return None
    return qmodels.Filter(must=[qmodels.FieldCondition(key="metadata.source", match=qmodels.MatchAny(any=sources))])


def collect_candidates(collection, query, *, scope, candidate_k, threshold, catalog=None, diagnostics=None):
    query_filter = source_filter(scope)
    kwargs = {"k": candidate_k, "score_threshold": threshold}
    if query_filter is not None:
        kwargs["filter"] = query_filter
    query_started = perf_counter()
    with measure_query_embeddings() as embedding_timings:
        raw = collection.similarity_search_with_score(query, **kwargs)
    query_seconds = perf_counter() - query_started
    if diagnostics is not None:
        diagnostics["vector_store_call_seconds"] = query_seconds
        diagnostics["query_vectorization"] = dict(embedding_timings)
        diagnostics["vector_store_query_and_overhead_seconds"] = max(0.0, query_seconds - sum(embedding_timings.values())) if embedding_timings else None
        diagnostics["timing_note"] = "Embedding timings include local Ollama communication; remainder includes DB/fusion/client overhead, not isolated DB execution."
    seen, candidates = set(), []
    allowed = set(scope.get("allowed_sources", []))
    preferred = set(scope.get("preferred_sources", []))
    rejected = []
    for rank, (doc, score) in enumerate(raw, 1):
        if allowed and doc.metadata.get("source") not in allowed:
            rejected.append({"rank": rank, "source": doc.metadata.get("source"), "reason": "outside_document_scope"})
            continue
        key = str(doc.metadata.get("_id")) if doc.metadata.get("_id") else (doc.metadata.get("source"), doc.metadata.get("parent_id"), doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        candidates.append({"doc": doc, "score": float(score), "candidate_rank": rank,
                           "chapter_match": bool(catalog and catalog.chapter_match(doc, scope.get("chapter_hint", ""))),
                           "preferred_document": doc.metadata.get("source") in preferred})
    return candidates, rejected


def select_candidates(candidates, query, *, limit, reranker=None, diagnostics=None):
    details = diagnostics if diagnostics is not None else {}
    items = [dict(item) for item in candidates]
    baseline_key = lambda item: (-int(item["chapter_match"]), -int(item["preferred_document"]), item["candidate_rank"])
    if reranker is None or not items:
        details["rerank"] = {"status": "disabled" if reranker is None else "skipped_empty"}
        return sorted(items, key=baseline_key)[:limit]
    started = perf_counter()
    try:
        # 文档名参与相关性评分。
        texts = [f"文档：{item['doc'].metadata.get('source', '')}\n内容：{item['doc'].page_content}" for item in items]
        result = reranker.score(query, texts)
        scores = [float(score) for score in result.scores]
        if len(scores) != len(items) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Cross-encoder must return one finite score per candidate")
        for item, score in zip(items, scores):
            item["rerank_score"] = score
        details["rerank"] = dict(result.diagnostics, status="ok", elapsed_seconds=perf_counter() - started)
        ranked = sorted(items, key=lambda item: (-item["rerank_score"], *baseline_key(item)))
        details["ranked_candidates"] = ranked
        return ranked[:limit]
    except Exception as exc:
        # 失败时保持已验证的检索范围。
        details["rerank"] = {"status": "fallback", "error_type": type(exc).__name__, "reason": str(exc)[:600],
                             "elapsed_seconds": perf_counter() - started}
        logging.getLogger(__name__).warning("Local reranker failed; using scoped rule ordering: %s", exc)
        return sorted(items, key=baseline_key)[:limit]


def retrieve(collection, query, *, scope, limit, candidate_k, threshold, catalog=None, reranker=None, diagnostics=None):
    details = diagnostics if diagnostics is not None else {}
    started = perf_counter()
    candidates, rejected = collect_candidates(collection, query, scope=scope, candidate_k=max(candidate_k, limit),
                                             threshold=threshold, catalog=catalog, diagnostics=details)
    details["candidate_retrieval_seconds"] = perf_counter() - started
    selected = select_candidates(candidates, query, limit=limit, reranker=reranker, diagnostics=details)
    # 记录全部候选评分，向 Agent 返回选中正文。
    scores = {item["candidate_rank"]: item.get("rerank_score") for item in details.pop("ranked_candidates", [])}
    candidates = [dict(item, rerank_score=scores[item["candidate_rank"]]) if item["candidate_rank"] in scores else item
                  for item in candidates]
    details["total_seconds"] = perf_counter() - started
    return candidates, selected, rejected


def trace_item(item, rank):
    doc = item["doc"]
    return {"rank": rank, "candidate_rank": item["candidate_rank"], "score": item["score"],
            "source": doc.metadata.get("source", ""), "parent_id": doc.metadata.get("parent_id", ""),
            "chunk_id": str(doc.metadata.get("_id", "")), "metadata": dict(doc.metadata),
            "content": doc.page_content, "chapter_match": item["chapter_match"],
            "preferred_document": item["preferred_document"], "rerank_score": item.get("rerank_score")}
