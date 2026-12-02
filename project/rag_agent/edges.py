from typing import Literal
from langgraph.types import Send
from .graph_state import State, AgentState
from config import MAX_ITERATIONS, MAX_TOOL_CALLS
from core.execution_logger import log_route

def route_after_rewrite(state: State) -> Literal["request_clarification", "agent"]:
    """根据重写后的问题列表和问题清晰度，决定下一步的路由"""
    if not state.get("questionIsClear", False):
        decision = "request_clarification"
    else:
        decision = [
                Send("agent", {"question": query, "question_index": idx, "messages": [],
                               "research_progress": {}, "research_stop_reason": "",
                               "required_questions": state.get("task_components", [])[idx]
                               if idx < len(state.get("task_components", [])) else [query],
                               "agent_scope": state.get("query_scopes", [])[idx]
                               if idx < len(state.get("query_scopes", [])) else state.get("retrieval_scope", {})})
                for idx, query in enumerate(state["rewrittenQuestions"])
            ]
    log_route("after_rewrite", decision, state)
    return decision
    
def route_after_orchestrator_call(state: AgentState) -> Literal["tools", "fallback_response", "collect_answer"]:
    iteration = state.get("iteration_count", 0)
    tool_count = state.get("tool_call_count", 0)

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if not tool_calls:
        decision = "collect_answer"
        log_route("after_orchestrator_call", decision, state)
        return decision

    # 计数包含当前响应；达到预算时允许交付答案。
    if iteration >= MAX_ITERATIONS or tool_count > MAX_TOOL_CALLS:
        decision = "fallback_response"
        log_route("after_orchestrator_call", decision, state)
        return decision
    
    decision = "tools"
    log_route("after_orchestrator_call", decision, state)
    return decision
