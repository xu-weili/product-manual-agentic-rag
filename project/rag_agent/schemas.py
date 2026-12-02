from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class QueryScopeIntent(BaseModel):
    """A model proposal; catalog IDs and explicit constraints are checked in code."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["all", "documents", "product"]
    document_ids: List[str] = Field(description="IDs copied from the supplied live document catalog; empty for an unrestricted question.")
    target_models: List[str] = Field(description="Exact product model identifiers from this turn or a clearly referenced prior turn. Not generic product categories.")
    reference_target: Literal["current_turn", "history_entity", "previous_document", "none"]
    reference_text: str = Field(description="Short verbatim phrase from the user identifying the requested documents or object; empty if unrestricted.")
    document_kind: str = Field(description="Requested document kind, copied from the user or catalog; empty if unspecified.")
    versions: List[str] = Field(description="Versions explicitly required by the user; empty if unspecified.")
    chapter_hint: str = Field(description="Chapter requested by the user; empty if unspecified.")


class ConversationScopeIntent(BaseModel):
    """The active subject, which may differ from sources consulted for comparison."""

    model_config = ConfigDict(extra="forbid")

    entities: List[str]
    document_ids: List[str]
    action: Literal["replace", "inherit", "independent", "compare"]


class QueryAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_clear: bool = Field(
        description="Whether the user's meaning and referenced object are clear. Missing private data does not itself make a clear question ambiguous."
    )
    questions: List[str] = Field(
        description="List of rewritten, self-contained questions."
    )
    clarification_needed: str = Field(
        description="Explanation if the question is unclear."
    )
    # 语义规划器对明确查询执行完整范围校验。
    scopes: List[QueryScopeIntent] = Field(default_factory=list)
    context: Optional[ConversationScopeIntent] = None
    missing_information: List[str] = Field(default_factory=list, description="Actual records, file bytes or observations needed to know an instance-specific value; do not invent them.")
