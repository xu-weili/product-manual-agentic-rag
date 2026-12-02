from typing import List, Annotated, Set
from langgraph.graph import MessagesState
import operator

def accumulate_or_reset(existing: List[dict], new: List[dict]) -> List[dict]:
    if new and any(item.get('__reset__') for item in new):
        return []
    return existing + new

def set_union(a: Set[str], b: Set[str]) -> Set[str]:
    return a | b

def append_unique(existing: List[str], new: List[str]) -> List[str]:
    return list(dict.fromkeys(existing + new))

class State(MessagesState):
    """State for main agent graph"""
    questionIsClear: bool = False
    conversation_summary: str = ""
    originalQuery: str = ""
    pendingQuery: str = ""
    pendingClarifications: List[str] = []   # 之前累积的澄清信息
    rewrittenQuestions: List[str] = []
    unmergedQuestions: List[str] = []       # 保留合并前改写，便于审计
    task_components: List[List[str]] = []   # 每个分支必须保留的完整子问题
    task_merge_audit: dict = {}            # 保守合并的接受或拒绝原因
    retrieval_scope: dict = {}             # 本轮范围；明确的新型号/文档覆盖旧范围
    active_context: dict = {}              # 已核验的对话主体，澄清时保留。
    query_analysis_audit: dict = {}        # 范围校验记录，不作为回答证据。
    query_scopes: List[dict] = []           # 每个并行子问题独立的检索范围
    agent_answers: Annotated[List[dict], accumulate_or_reset] = []  # 代理回答列表，支持累积或重置
    answer_delivery_mode: str = ""         # 单分支直出或多分支模型综合

class AgentState(MessagesState):
    """State for individual agent subgraph"""
    question: str = ""
    question_index: int = 0
    required_questions: List[str] = []                                      # 分支私有需求；避免并行回写主图字段
    agent_scope: dict = {}                                                 # 子任务范围独立；不回写主图范围
    context_summary: str = ""
    research_progress: dict = {}                                             # 仅当前分支的实际工具进度
    research_stop_reason: str = ""
    retrieval_keys: Annotated[Set[str], set_union] = set()                  # 已检索的查询键与父块 ID。
    retrieved_contexts: Annotated[List[str], append_unique] = []
    final_answer: str = ""
    agent_answers: List[dict] = []
    tool_call_count: Annotated[int, operator.add] = 0
    iteration_count: Annotated[int, operator.add] = 0
