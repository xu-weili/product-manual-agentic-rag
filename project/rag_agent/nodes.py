from typing import Literal, Set
import json
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, AIMessage, ToolMessage
from langgraph.types import Command
from .graph_state import State, AgentState
from .query_analysis import QueryAnalysisSession
from .retrieval_scope import extract_models, scope_prompt
from .semantic_scope import ScopeProtocolError, SemanticScopePlanner
from .prompts import *
import config
from .research_control import advance_progress, message_evidence, progress_prompt, progress_summary, query_key, unique_queries
from .task_merge import plan_research_tasks, task_requirements_prompt
from utils import estimate_context_tokens
from config import BASE_TOKEN_THRESHOLD, CHILD_CHUNK_SEPARATOR, MAIN_HISTORY_MESSAGES_TO_KEEP, TOKEN_GROWTH_FACTOR

if MAIN_HISTORY_MESSAGES_TO_KEEP < 2:
    raise ValueError("MAIN_HISTORY_MESSAGES_TO_KEEP must be at least 2.")

PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP = max(MAIN_HISTORY_MESSAGES_TO_KEEP - 1, 0)

def _is_plain_conversation_message(msg) -> bool:
    return (
        isinstance(msg, (HumanMessage, AIMessage))
        and not getattr(msg, "tool_calls", None)
        and not getattr(msg, "name", None)
    )

def _name_internal_message(message, name):
    """标记子图内部消息。"""
    return message.model_copy(update={"name": name})

def _retrieval_contexts(messages) -> list[str]:
    contexts = [part for message in messages for part in message_evidence(message)]
    return list(dict.fromkeys(contexts))

def _format_conversation(messages) -> str:

    lines = []
    for msg in messages:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)

def _remove_messages_not_in(messages, keep_ids):

    removals = []
    for msg in messages:
        msg_id = getattr(msg, "id", None)
        if isinstance(msg, SystemMessage) or not msg_id:
            continue
        if msg_id not in keep_ids:
            removals.append(RemoveMessage(id=msg_id))
    return removals

def _recent_conversation(messages, pending_query="") -> list:
    """提取当前提问之前的近期对话，排除单独传入的待澄清消息。"""
    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    recent_messages = plain_messages[:-1]

    if pending_query:
        for index in range(len(recent_messages) - 1, -1, -1):
            msg = recent_messages[index]
            if isinstance(msg, HumanMessage) and str(msg.content).strip() == pending_query:
                return recent_messages[:index]

    return recent_messages

def summarize_history(state: State, llm):
    """总结对话历史，以便保持上下文的可管理性。"""
    messages = state.get("messages", [])
    updates = {"agent_answers": [{"__reset__": True}], "answer_delivery_mode": ""}

    if not messages:
        return updates

    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    keep_count = PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP
    messages_to_summarize = plain_messages[:-keep_count] if len(plain_messages) > keep_count else []
    keep_ids = {getattr(msg, "id", None) for msg in plain_messages[-keep_count:]}
    keep_ids.discard(None)

    removals = _remove_messages_not_in(messages, keep_ids)
    if removals:
        updates["messages"] = removals

    if not messages_to_summarize:
        return updates

    existing_summary = state.get("conversation_summary", "").strip()
    conversation = "Existing summary:\n"
    conversation += f"{existing_summary or '(none)'}\n\n"
    conversation += "New messages to merge into the summary:\n"
    conversation += _format_conversation(messages_to_summarize)

    summary_response = llm.invoke([
        SystemMessage(content=get_conversation_summary_prompt()),
        HumanMessage(content=conversation),
    ])
    updates["conversation_summary"] = summary_response.content.strip()
    return updates

def rewrite_query(state: State, llm, scope_resolver=None):
    """重写用户查询，以便更好地检索相关信息。"""
    last_message = state["messages"][-1]
    current_query = str(last_message.content).strip()
    conversation_summary = state.get("conversation_summary", "").strip()
    pending_query = state.get("pendingQuery", "").strip()
    pending_clarifications = state.get("pendingClarifications", [])
    recent_messages = _recent_conversation(state["messages"], pending_query)

    context_parts = []
    if conversation_summary:
        context_parts.append(f"Conversation Summary:\n{conversation_summary}")
    if recent_messages:
        context_parts.append(f"Recent Conversation:\n{_format_conversation(recent_messages)}")

    if pending_query:

        clarifications = [*pending_clarifications, current_query]
        clarification_text = "\n".join(
            f"{index}. {value}" for index, value in enumerate(clarifications, start=1)
        )
        context_parts.append(
            f"Unresolved User Query:\n{pending_query}\n\n"
            f"User Clarifications:\n{clarification_text}"
        )
        original_query = f"{pending_query}\nClarifications:\n{clarification_text}"
    else:
        clarifications = []
        context_parts.append(f"User Query:\n{current_query}")
        original_query = current_query

    active_scope = {}
    planner = snapshot = None
    previous_scope = state.get("active_context") or state.get("retrieval_scope", {})
    if scope_resolver is not None:
        planner = SemanticScopePlanner(scope_resolver.catalog,
                                       max_cards=config.SCOPE_CATALOG_MAX_CARDS,
                                       excerpt_chars=config.SCOPE_CARD_EXCERPT_CHARS)
        snapshot = planner.snapshot(original_query, previous_scope)
        context_parts.append("Live document catalog and validated conversation context:\n" +
                             json.dumps(planner.prompt_context(snapshot, previous_scope), ensure_ascii=False))
    context_section = "\n\n".join(context_parts)
    analysis_session = QueryAnalysisSession(llm)
    analysis_messages = [SystemMessage(content=get_rewrite_query_prompt()), HumanMessage(content=context_section)]
    response = analysis_session.invoke(analysis_messages)
    analysis_audit = analysis_session.audit
    clarification_message_update = (
        [_name_internal_message(last_message, "clarification_response")]
        if pending_query else []
    )

    semantic_result = None
    if planner is not None:
        history_text = conversation_summary + "\n" + _format_conversation(recent_messages)
        user_history_text = "\n".join(str(m.content) for m in recent_messages if isinstance(m, HumanMessage))
        repairs = config.SCOPE_ANALYSIS_REPAIR_ATTEMPTS
        if repairs not in (0, 1):
            raise ValueError("SCOPE_ANALYSIS_REPAIR_ATTEMPTS必须为0或1，不能无限重试范围推断")
        for attempt in range(repairs + 1):
            try:
                semantic_result = planner.resolve(original_query, previous_scope, response, snapshot,
                                                  history_text=history_text, user_history_text=user_history_text)
                break
            except ScopeProtocolError as exc:
                analysis_audit["validation_errors"].append(str(exc))
                if attempt == repairs:
                    raise
                # 校正提案时保留文档范围约束。
                correction = (
                    f"上一个范围提案未通过校验：{exc}\n"
                    "请重新核对最初的用户输入、历史和目录，纠正该提案。"
                    "草稿中的内容不是用户提供的新事实；不要为了通过校验而扩大检索范围或删掉用户需求。"
                    "特别区分目录介绍的型号与用户明确指定的实际型号；仅指明手册而未给出型号时，"
                    "可以选择文档ID，不能把目录型号填成用户已明确的target_models或活动设备。"
                    "仍返回原定6字段JSON；确有歧义时给具体澄清，不编造标识。"
                )
                analysis_audit["scope_corrections"] += 1
                response = analysis_session.invoke(analysis_messages + [
                    AIMessage(content=response.model_dump_json(), name="unvalidated_scope_draft"), HumanMessage(content=correction)],
                    purpose="scope_correction")
        active_scope = semantic_result["scope"]
        if active_scope["needs_clarification"]:
            return {"questionIsClear": False, "originalQuery": "", "pendingQuery": pending_query or current_query,
                    "pendingClarifications": clarifications, "rewrittenQuestions": [], "query_scopes": [],
                    "unmergedQuestions": [], "task_components": [], "task_merge_audit": {},
                    "retrieval_scope": active_scope,
                    "query_analysis_audit": analysis_audit,
                    "messages": clarification_message_update + [AIMessage(content=active_scope["clarification"], name="clarification")]}

    questions = response.questions
    if questions and response.is_clear:
        scopes = semantic_result["query_scopes"] if semantic_result else []
        if config.RESEARCH_CONTROL_ENABLED:
            if scopes:
                # 相同查询在不同文档范围中分别执行。
                seen, pairs = set(), []
                for question, scoped in zip(questions, scopes):
                    key = (query_key(question), json.dumps(scoped, ensure_ascii=False, sort_keys=True))
                    if key not in seen:
                        seen.add(key)
                        pairs.append((question, scoped))
                questions, scopes = [p[0] for p in pairs], [p[1] for p in pairs]
            else:
                questions = unique_queries(questions)
        plan = plan_research_tasks(original_query, questions, active_scope, scopes,
                                   scope_resolver.catalog if scope_resolver else None,
                                   enabled=config.CONSERVATIVE_TASK_MERGE_ENABLED and config.RESEARCH_CONTROL_ENABLED,
                                   max_tools=config.MAX_TOOL_CALLS, max_iterations=config.MAX_ITERATIONS)
        return {
            "questionIsClear": True,
            "originalQuery": original_query,
            "pendingQuery": "",
            "pendingClarifications": [],
            **plan,
            "retrieval_scope": active_scope,
            "active_context": semantic_result["active_context"] if semantic_result else state.get("active_context", {}),
            "query_analysis_audit": analysis_audit,
            "messages": clarification_message_update,
        }

    clarification = (response.clarification_needed or "").strip() or "请补充当前问题中尚未明确的对象或条件。"
    return {
        "questionIsClear": False,
        "originalQuery": "",
        "pendingQuery": pending_query or current_query,
        "pendingClarifications": clarifications,
        "rewrittenQuestions": [],
        "unmergedQuestions": [], "task_components": [], "task_merge_audit": {},
        "retrieval_scope": active_scope,
        "query_analysis_audit": analysis_audit,
        "query_scopes": [],
        "messages": clarification_message_update + [
            AIMessage(content=clarification, name="clarification")
        ],
    }

def request_clarification(state: State):
    """请求用户澄清问题"""
    return {}


def orchestrator(state: AgentState, llm_with_tools):
    """Agent 的大脑，调用 LLM 决定下一步"""
    context_summary = state.get("context_summary", "").strip()
    sys_msg = SystemMessage(content=get_orchestrator_prompt() + "\n\n" + scope_prompt(state.get("agent_scope", {})))
    sys_msg.content += task_requirements_prompt(state.get("required_questions", []))
    if config.RESEARCH_CONTROL_ENABLED:
        sys_msg.content += progress_prompt(state.get("research_progress", {}))
    summary_injection = (
        [HumanMessage(content=f"[COMPRESSED CONTEXT FROM PRIOR RESEARCH]\n\n{context_summary}")]
        if context_summary else []
    )
    if not state.get("messages"):
        human_msg = HumanMessage(content=state["question"], name="agent_question")
        force_search = HumanMessage(content="YOU MUST CALL 'search_child_chunks' AS THE FIRST STEP TO ANSWER THIS QUESTION.")
        response = llm_with_tools.invoke([sys_msg] + summary_injection + [human_msg, force_search])
        response = _name_internal_message(response, "agent_response")
        updates = {"messages": [human_msg, response], "tool_call_count": len(response.tool_calls or []), "iteration_count": 1}
        if config.RESEARCH_CONTROL_ENABLED and not response.tool_calls:
            updates["messages"][-1] = AIMessage(content="本次尚未取回可用的文档证据，无法依据现有资料回答该问题。", name="agent_response")
            updates["research_stop_reason"] = "no_evidence"
        return updates

    response = llm_with_tools.invoke([sys_msg] + summary_injection + state["messages"])
    response = _name_internal_message(response, "agent_response")
    tool_calls = response.tool_calls if hasattr(response, "tool_calls") else []
    updates = {"messages": [response], "tool_call_count": len(tool_calls) if tool_calls else 0, "iteration_count": 1}
    if config.RESEARCH_CONTROL_ENABLED and not tool_calls:
        has_evidence = bool(state.get("retrieved_contexts") or _retrieval_contexts(state.get("messages", [])))
        updates["research_stop_reason"] = "model_final_answer" if has_evidence else "no_evidence"
        if not has_evidence:
            updates["messages"] = [AIMessage(content="本次未检索到可用的文档证据，无法依据现有资料回答该问题。", name="agent_response")]
    return updates

def fallback_response(state: AgentState, llm):
    """当达到迭代或工具调用限制时，生成最终回答"""
    seen = set()
    unique_contents = []
    for content in _retrieval_contexts(state["messages"]):
        if content not in seen:
            unique_contents.append(content)
            seen.add(content)

    context_summary = state.get("context_summary", "").strip()
    reason = state.get("research_stop_reason") or "research_budget"
    if config.RESEARCH_CONTROL_ENABLED and not state.get("retrieved_contexts") and not unique_contents and not context_summary:
        return {"messages": [AIMessage(content="本次未检索到可用的文档证据，无法依据现有资料回答该问题。", name="agent_response")],
                "research_stop_reason": reason}

    context_parts = []
    if context_summary:
        context_parts.append(f"## Compressed Research Context (from prior iterations)\n\n{context_summary}")
    if unique_contents:
        context_parts.append(
            "## Retrieved Data (current iteration)\n\n" +
            "\n\n".join(f"--- DATA SOURCE {i} ---\n{content}" for i, content in enumerate(unique_contents, 1))
        )

    context_text = "\n\n".join(context_parts) if context_parts else "No data was retrieved from the documents."
    requirements = task_requirements_prompt(state.get("required_questions", []))
    requirements_context = requirements + "\n\n" if requirements else ""

    prompt_content = (
        f"USER QUERY: {state.get('question')}\n\n"
        f"{requirements_context}"
        f"{context_text}\n\n{scope_prompt(state.get('agent_scope', {}))}\n\n"
        f"INSTRUCTION:\nProvide the best possible answer using only the data above."
    )
    response = llm.invoke([SystemMessage(content=get_fallback_response_prompt()), HumanMessage(content=prompt_content)])
    response = _name_internal_message(response, "agent_response")
    return {"messages": [response], "research_stop_reason": reason}

def should_compress_context(state: AgentState) -> Command[Literal["compress_context", "orchestrator", "fallback_response"]]:
    """检查是否需要压缩上下文，如果超过阈值则压缩"""
    messages = state["messages"]

    new_ids: Set[str] = set()
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc["name"] == "retrieve_parent_chunks":
                    raw = tc["args"].get("parent_id") or tc["args"].get("id") or tc["args"].get("ids") or []
                    if isinstance(raw, str):
                        new_ids.add(f"parent::{raw}")
                    else:
                        new_ids.update(f"parent::{r}" for r in raw)

                elif tc["name"] == "search_child_chunks":
                    query = tc["args"].get("query", "")
                    if query:
                        new_ids.add(f"search::{query}")
            break

    updated_ids = state.get("retrieval_keys", set()) | new_ids
    progress = advance_progress(state) if config.RESEARCH_CONTROL_ENABLED else {}
    if config.RESEARCH_CONTROL_ENABLED:
        updated_ids = ({f"search::{query}" for query in progress.get("completed_search_queries", [])}
                       | {f"parent::{parent}" for parent in progress.get("completed_parent_ids", [])})
        if progress.get("no_new_evidence_rounds", 0) >= config.MAX_NO_NEW_EVIDENCE_ROUNDS:
            reason = "consecutive_tool_errors" if progress.get("last_tool_errors") else "no_new_evidence"
            return Command(update={"research_progress": progress, "retrieval_keys": updated_ids,
                                   "retrieved_contexts": _retrieval_contexts(messages), "research_stop_reason": reason},
                           goto="fallback_response")

    current_token_messages = estimate_context_tokens(messages)
    current_token_summary = estimate_context_tokens([HumanMessage(content=state.get("context_summary", ""))])
    current_tokens = current_token_messages + current_token_summary

    max_allowed = BASE_TOKEN_THRESHOLD + int(current_token_summary * TOKEN_GROWTH_FACTOR)

    goto = "compress_context" if current_tokens > max_allowed else "orchestrator"
    return Command(
        update={
            "retrieval_keys": updated_ids,
            "retrieved_contexts": _retrieval_contexts(messages),
            "research_progress": progress,
        },
        goto=goto,
    )

def compress_context(state: AgentState, llm):
    """压缩上下文"""
    messages = state["messages"]
    existing_summary = state.get("context_summary", "").strip()

    if not messages:
        return {}

    conversation_text = f"USER QUESTION:\n{state.get('question')}\n\n{scope_prompt(state.get('agent_scope', {}))}\n\nConversation to compress:\n\n"
    requirements = task_requirements_prompt(state.get("required_questions", []))
    if requirements:
        conversation_text += requirements + "\n\n"
    if existing_summary:
        conversation_text += f"[PRIOR COMPRESSED CONTEXT]\n{existing_summary}\n\n"

    for msg in messages[1:]:
        if isinstance(msg, AIMessage):
            tool_calls_info = ""
            if getattr(msg, "tool_calls", None):
                calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in msg.tool_calls)
                tool_calls_info = f" | Tool calls: {calls}"
            conversation_text += f"[ASSISTANT{tool_calls_info}]\n{msg.content or '(tool call only)'}\n\n"
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "tool")
            conversation_text += f"[TOOL RESULT — {tool_name}]\n{msg.content}\n\n"

    summary_response = llm.invoke([SystemMessage(content=get_context_compression_prompt()), HumanMessage(content=conversation_text)])
    new_summary = summary_response.content

    retrieved_ids: Set[str] = state.get("retrieval_keys", set())
    if retrieved_ids:
        parent_ids = sorted(r for r in retrieved_ids if r.startswith("parent::"))
        search_queries = sorted(r.replace("search::", "") for r in retrieved_ids if r.startswith("search::"))

        block = "\n\n---\n**Already executed (do NOT repeat):**\n"
        if parent_ids:
            block += "Parent chunks retrieved:\n" + "\n".join(f"- {p.replace('parent::', '')}" for p in parent_ids) + "\n"
        if search_queries:
            block += "Search queries already run:\n" + "\n".join(f"- {q}" for q in search_queries) + "\n"
        new_summary += block

    return {"context_summary": new_summary, "messages": [RemoveMessage(id=m.id) for m in messages[1:]]}

def collect_answer(state: AgentState):
    """收集最终回答和相关上下文"""
    last_message = state["messages"][-1]
    is_valid = isinstance(last_message, AIMessage) and last_message.content and not last_message.tool_calls
    answer = last_message.content if is_valid else "Unable to generate an answer."
    return {
        "final_answer": answer,
        "agent_answers": [{
            "index": state["question_index"],
            "question": state["question"],
            "task_components": state.get("required_questions", [state["question"]]),
            "answer": answer,
            "contexts": state.get("retrieved_contexts", []),
            "retrieval_scope": state.get("agent_scope", {}),
            "research_progress": progress_summary(state.get("research_progress", {})),
            "research_stop_reason": state.get("research_stop_reason", ""),
        }]
    }


def aggregate_answers(state: State, llm):
    """聚合所有子代理的回答，生成最终的综合回答"""
    messages = state.get("messages", [])
    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    keep_ids = {getattr(msg, "id", None) for msg in plain_messages[-PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP:]}
    keep_ids.discard(None)
    removals = _remove_messages_not_in(messages, keep_ids)

    if not state.get("agent_answers"):
        return {"messages": removals + [AIMessage(content="No answers were generated.")]}

    sorted_answers = sorted(state["agent_answers"], key=lambda x: x["index"])
    if config.RESEARCH_CONTROL_ENABLED and len(sorted_answers) == 1:
        answer = sorted_answers[0].get("answer")
        if isinstance(answer, str) and answer.strip():
            return {"messages": removals + [AIMessage(content=answer)], "answer_delivery_mode": "single_agent_passthrough"}

    formatted_answers = ""
    for i, ans in enumerate(sorted_answers, start=1):
        formatted_answers += (f"\nRetrieved response {i}:\n"f"{ans['answer']}\n")

    user_message = HumanMessage(content=f"""Original user question: {state["originalQuery"]}\n{scope_prompt(state.get('retrieval_scope', {}))}\nRetrieved answers:{formatted_answers}""")
    synthesis_response = llm.invoke([SystemMessage(content=get_aggregation_prompt()), user_message])
    return {"messages": removals + [AIMessage(content=synthesis_response.content)], "answer_delivery_mode": "model_aggregate"}
