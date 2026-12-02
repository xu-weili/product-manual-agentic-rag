from langchain_core.tools import tool
import config
from db.parent_store_manager import ParentStoreManager
from core.execution_logger import log_error, log_tool_end, log_tool_start
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.runnables import RunnableConfig
from time import perf_counter
from uuid import uuid4
from typing import Annotated
from langgraph.prebuilt import InjectedState
from .retrieval import retrieve, trace_item
from .retrieval_scope import extract_models, identifier_key
from .research_control import query_key

class ToolFactory:
    
    def __init__(self, collection, catalog=None, reranker=None):
        self.collection = collection
        self.catalog = catalog
        self.reranker = reranker
        self.parent_store_manager = ParentStoreManager()
    
    @staticmethod
    def _record_retrieval(runtime_config, data):
        if not (runtime_config or {}).get("metadata", {}).get("capture_retrieval_trace"):
            return
        try:
            # 使用当前工具的回调上下文，避免继承父图的回调管理器。

            dispatch_custom_event("manual_retrieval", data)
        except Exception as exc:
            # 追踪失败不影响检索。
            log_error("retrieval_trace", exc)

    def _search_child_chunks(self, query: str, limit: int = config.DEFAULT_RETRIEVAL_K, runtime_config: RunnableConfig = None,
                             _state: Annotated[dict, InjectedState] = None) -> str:
        """搜索文档片段，以查找与用户问题相关的证据。

        将此作为首次检索步骤。结果包含父ID、文件名以及子块的简短摘录。
        如果摘录内容相关但过于零散，无法确定回答时，请使用返回的父ID调用 retrieve_parent_chunks。搜索与用户问题相关的文档片段。
        
        Args:
            query: Focused search query with concrete keywords from the question.包含问题中具体关键词的聚焦搜索查询。
            limit: Maximum number of child chunks to return.返回的最大子片段数量。
        """
        scope = (_state or {}).get("agent_scope", (_state or {}).get("retrieval_scope", {}))
        log_tool_start("search_child_chunks", {"query": query, "limit": limit, "scope": scope})
        started = perf_counter()
        event = {"call_id": uuid4().hex, "tool": "search_child_chunks", "query": query, "limit": limit, "scope": scope,
                 "candidate_k": config.RETRIEVAL_CANDIDATE_K, "score_threshold": config.RETRIEVAL_SCORE_THRESHOLD}
        try:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("limit必须为正整数")
            limit = min(limit, config.MAX_RETRIEVAL_RESULTS)
            if scope.get("needs_clarification") or ((scope.get("mode") == "document" or scope.get("scope_protocol")) and not scope.get("allowed_sources")):
                output = "SCOPE_UNRESOLVED: 请先确定本轮型号或文档范围。"
                self._record_retrieval(runtime_config, {**event, "status": "blocked", "results": []})
                return output
            if self.catalog is not None:
                self.catalog.check_scope_revision(scope)
            target_models = {identifier_key(m) for m in scope.get("models", [])}
            query_models = self.catalog.model_mentions(query, extra=scope.get("models", [])) if self.catalog else extract_models(query)
            if target_models and any(identifier_key(m) not in target_models for m in query_models):
                output = "OUT_OF_SCOPE_QUERY: 搜索词中的型号超出本轮范围，请使用 " + "、".join(scope["models"])
                self._record_retrieval(runtime_config, {**event, "status": "blocked", "results": []})
                return output
            progress = (_state or {}).get("research_progress", {})
            if config.RESEARCH_CONTROL_ENABLED and query_key(query) in progress.get("completed_search_keys", []):
                self._record_retrieval(runtime_config, {**event, "status": "skipped", "reason": "already_searched", "results": []})
                return "RESEARCH_ALREADY_SEARCHED: 此查询已执行，请核对先前取回的原文或摘要；只搜索尚缺的具体信息。"
            if self.catalog is not None:
                self.catalog.refresh()
            retrieval_details = {}
            candidates, selected, rejected = retrieve(
                self.collection, query, scope=scope, limit=limit,
                candidate_k=config.RETRIEVAL_CANDIDATE_K,
                threshold=config.RETRIEVAL_SCORE_THRESHOLD, catalog=self.catalog,
                reranker=self.reranker, diagnostics=retrieval_details,
            )
            if self.catalog is not None:
                self.catalog.check_scope_revision(scope)
            results = [item["doc"] for item in selected]
            self._record_retrieval(runtime_config, {
                **event, "status": "ok", "latency_seconds": perf_counter() - started,
                "retrieval_mode": str(getattr(self.collection, "retrieval_mode", "unknown")),
                "score_note": "Qdrant score; HYBRID uses default RRF fusion. This is not a probability.",
                "selection_note": "Scoped ONNX cross-encoder ranking; disabled/failure uses chapter/document preference." if self.reranker else "Deduplication and stable preference for textual chapter anchors/model-associated documents; no neural reranker.",
                "stage_timings": retrieval_details,
                "rerank_cache_hit": bool(retrieval_details.get("rerank", {}).get("cache_hit", False)),
                "rerank_score_note": "Raw cross-encoder logits, not probabilities or correctness scores.",
                "candidate_count": len(candidates), "returned_count": len(selected), "return_limit": limit,
                "candidates": [trace_item(item, rank) for rank, item in enumerate(candidates, 1)],
                "rejected_candidates": rejected,
                "results": [trace_item(item, rank) for rank, item in enumerate(selected, 1)],
            })
            if not results:
                output = "NO_RELEVANT_CHUNKS"
                log_tool_end("search_child_chunks", output)
                return output

            output = config.CHILD_CHUNK_SEPARATOR.join([
                f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
                f"File Name: {doc.metadata.get('source', '')}\n"
                f"Content: {doc.page_content.strip()}"
                for doc in results
            ])
            log_tool_end("search_child_chunks", output)
            return output

        except Exception as e:
            self._record_retrieval(runtime_config, {
                **event, "status": "error", "latency_seconds": perf_counter() - started,
                "error": str(e), "results": [],
            })
            log_error("search_child_chunks", e)
            output = f"RETRIEVAL_ERROR: {str(e)}"
            log_tool_end("search_child_chunks", output)
            return output
    
    def _retrieve_parent_chunks(self, parent_id: str, runtime_config: RunnableConfig = None,
                                _state: Annotated[dict, InjectedState] = None) -> str:
        """为相关的子块搜索结果检索完整的父块。

        仅当 search_child_chunks 返回了相关的 parent_id，且子块摘录需要更多上下文时，
        才使用此工具。不要对压缩上下文中已存在的 parent ID 调用此工具。

        Args:
            parent_id: Parent chunk ID returned by search_child_chunks.由 search_child_chunks 返回的父块 ID。
        """
        scope = (_state or {}).get("agent_scope", (_state or {}).get("retrieval_scope", {}))
        log_tool_start("retrieve_parent_chunks", {"parent_id": parent_id, "scope": scope})
        started = perf_counter()
        event = {"call_id": uuid4().hex, "tool": "retrieve_parent_chunks", "parent_id": parent_id, "scope": scope}
        try:
            if scope.get("needs_clarification") or ((scope.get("mode") == "document" or scope.get("scope_protocol")) and not scope.get("allowed_sources")):
                self._record_retrieval(runtime_config, {**event, "status": "blocked", "results": []})
                return "SCOPE_UNRESOLVED: 请先确定本轮检索范围。"
            if self.catalog is not None:
                self.catalog.check_scope_revision(scope)
            progress = (_state or {}).get("research_progress", {})
            if config.RESEARCH_CONTROL_ENABLED and parent_id in progress.get("completed_parent_ids", []):
                self._record_retrieval(runtime_config, {**event, "status": "skipped", "reason": "already_retrieved_parent", "results": []})
                return "RESEARCH_ALREADY_RETRIEVED_PARENT: 该父块已取回，请使用已提供的原文或摘要，不要重复读取。"
            parent = self.parent_store_manager.load_content(parent_id)
            if self.catalog is not None:
                self.catalog.check_scope_revision(scope)
            if parent and scope.get("allowed_sources") and parent.get("metadata", {}).get("source") not in scope["allowed_sources"]:
                self._record_retrieval(runtime_config, {**event, "status": "blocked", "reason": "outside_document_scope"})
                return "OUT_OF_SCOPE_PARENT: 该父块不属于本轮指定的文档，请使用范围内的检索结果。"
            self._record_retrieval(runtime_config, {
                **event, "status": "ok" if parent else "not_found",
                "latency_seconds": perf_counter() - started, "parent": parent,
            })
            if not parent:
                output = "NO_PARENT_DOCUMENT"
                log_tool_end("retrieve_parent_chunks", output)
                return output

            output = (
                f"Parent ID: {parent.get('parent_id', 'n/a')}\n"
                f"File Name: {parent.get('metadata', {}).get('source', 'unknown')}\n"
                f"Content: {parent.get('content', '').strip()}"
            )
            log_tool_end("retrieve_parent_chunks", output)
            return output

        except Exception as e:
            self._record_retrieval(runtime_config, {
                **event, "status": "error", "latency_seconds": perf_counter() - started,
                "error": str(e),
            })
            log_error("retrieve_parent_chunks", e)
            output = f"PARENT_RETRIEVAL_ERROR: {str(e)}"
            log_tool_end("retrieve_parent_chunks", output)
            return output
    
    def create_tools(self) -> list:
        """Create and return the list of tools. 创建并返回工具列表。"""
        search_tool = tool("search_child_chunks")(self._search_child_chunks)
        retrieve_tool = tool("retrieve_parent_chunks")(self._retrieve_parent_chunks)
        
        return [search_tool, retrieve_tool]
