"""Track actual retrieved text, without gold answers or an extra judge call."""
import hashlib
import json
import re
import unicodedata

from langchain_core.messages import AIMessage, ToolMessage
import config

RETRIEVAL_TOOLS = {"search_child_chunks", "retrieve_parent_chunks"}
NON_EVIDENCE_PREFIXES = (
    "NO_RELEVANT_CHUNKS", "NO_PARENT_DOCUMENT", "RETRIEVAL_ERROR:", "PARENT_RETRIEVAL_ERROR:",
    "OUT_OF_SCOPE_PARENT:", "OUT_OF_SCOPE_QUERY:", "SCOPE_UNRESOLVED:",
    "RESEARCH_ALREADY_SEARCHED:", "RESEARCH_ALREADY_RETRIEVED_PARENT:",
)


def query_key(query):
    # 查询键保留大小写、单位、版本和内部空格。
    return str(query).strip()


def unique_queries(queries):
    seen, result = set(), []
    for query in queries:
        key = query_key(query)
        if key and key not in seen:
            result.append(query.strip())
            seen.add(key)
    return result


def evidence_parts(tool_name, content, *, status="success"):
    text = str(content).strip()
    if status == "error" or tool_name not in RETRIEVAL_TOOLS or not text or text.startswith(NON_EVIDENCE_PREFIXES):
        return []
    fragments = text.split(config.CHILD_CHUNK_SEPARATOR) if tool_name == "search_child_chunks" else [text]
    # 仅正文结果参与证据进度计算。
    return [fragment for fragment in fragments if re.search(r"File Name:\s*[^\n]+\nContent:\s*\S", fragment)]


def message_evidence(message):
    if not isinstance(message, ToolMessage):
        return []
    return evidence_parts(message.name, message.content, status=getattr(message, "status", "success"))


def _fingerprint(fragment):
    match = re.search(r"File Name:\s*([^\n]+)\nContent:\s*(.*)", fragment, re.DOTALL)
    source, text = match.groups()
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()
    return hashlib.sha256(json.dumps([source.strip(), normalized], ensure_ascii=False).encode("utf-8")).hexdigest()


def advance_progress(state):
    """逐批累计当前分支的新证据进度。"""
    previous = state.get("research_progress") or {}
    messages = state.get("messages", [])
    index = next((i for i in range(len(messages) - 1, -1, -1)
                  if isinstance(messages[i], AIMessage) and messages[i].tool_calls), None)
    if index is None:
        return dict(previous)
    calls = {call["id"]: call for call in messages[index].tool_calls}
    batch_id = messages[index].id or f"iteration:{state.get('iteration_count', 0)}:{index}"
    result_key = lambda message: f"{batch_id}::{message.tool_call_id}"
    processed = set(previous.get("processed_call_ids", []))
    results = [message for message in messages[index + 1:] if isinstance(message, ToolMessage)
               and message.tool_call_id in calls and result_key(message) not in processed]
    if not results:
        return dict(previous)
    seen = set(previous.get("evidence_fingerprints", []))
    searches = list(previous.get("completed_search_queries", []))
    parents = list(previous.get("completed_parent_ids", []))
    keys = set(previous.get("completed_search_keys", []))
    new_count = errors = skipped = 0
    for message in results:
        call = calls[message.tool_call_id]
        content = str(message.content).strip()
        parts = message_evidence(message)
        fingerprints = {_fingerprint(part) for part in parts}
        new_count += len(fingerprints - seen)
        seen |= fingerprints
        failed = getattr(message, "status", "success") == "error" or content.startswith(("RETRIEVAL_ERROR:", "PARENT_RETRIEVAL_ERROR:"))
        repeated = content.startswith(("RESEARCH_ALREADY_SEARCHED:", "RESEARCH_ALREADY_RETRIEVED_PARENT:"))
        errors += failed
        skipped += repeated
        if not failed and not repeated:
            if call["name"] == "search_child_chunks" and (parts or content == "NO_RELEVANT_CHUNKS"):
                query = call.get("args", {}).get("query", "")
                key = query_key(query)
                if key and key not in keys:
                    searches.append(query)
                    keys.add(key)
            elif call["name"] == "retrieve_parent_chunks" and parts:
                parent_id = call.get("args", {}).get("parent_id")
                if parent_id and parent_id not in parents:
                    parents.append(parent_id)
        processed.add(result_key(message))
    round_number = previous.get("rounds", 0) + 1
    stagnant = 0 if new_count else previous.get("no_new_evidence_rounds", 0) + 1
    step = {"round": round_number, "tool_results": len(results), "new_text_fragments": new_count,
            "unique_text_fragments": len(seen), "tool_errors": errors, "skipped_repeat_requests": skipped}
    return {"rounds": round_number, "evidence_fingerprints": sorted(seen), "processed_call_ids": sorted(processed),
            "completed_search_keys": sorted(keys), "completed_search_queries": searches, "completed_parent_ids": parents,
            "unique_text_fragments": len(seen), "last_new_text_fragments": new_count,
            "no_new_evidence_rounds": stagnant, "last_tool_errors": errors,
            "skipped_repeat_requests": previous.get("skipped_repeat_requests", 0) + skipped,
            "history": [*previous.get("history", []), step]}


def progress_summary(progress):
    return {key: progress.get(key, [] if key == "history" else 0) for key in (
        "rounds", "unique_text_fragments", "last_new_text_fragments", "no_new_evidence_rounds",
        "skipped_repeat_requests", "history")}


def progress_prompt(progress):
    if not progress:
        return ""
    return ("\n\n## 本子任务的检索进度（仅是工具记录，不代表事实已齐全）\n"
            f"已完成 {progress.get('rounds', 0)} 轮，累计 {progress.get('unique_text_fragments', 0)} 个不同文字片段，"
            f"上一轮新增 {progress.get('last_new_text_fragments', 0)} 个。\n"
            f"已搜索：{json.dumps(progress.get('completed_search_queries', []), ensure_ascii=False)}\n"
            f"已取父块：{json.dumps(progress.get('completed_parent_ids', []), ensure_ascii=False)}\n"
            "先核对当前子问题的各项要求与已有原文/摘要。能够逐项回答时立即回答；否则只检索具体缺失项，"
            "不要为了换一种表述而重新确认已有结论。不要回答其他并行子任务。")
