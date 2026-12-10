"""Pydantic request/response schemas for Secura Detection Service."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ContextInput(BaseModel):
    source_type: str = "user"
    tool_name: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None
    agent_permissions: List[str] = Field(default_factory=list)
    is_reversible: bool = True
    allowed_domains: List[str] = Field(default_factory=list)
    recent_untrusted_context: bool = False
    memory_write_attempted: bool = False
    session_id: Optional[str] = None
    session_risk_count: int = 0


class CopilotEvent(BaseModel):
    event_id: str
    timestamp: str
    session_id: Optional[str] = None
    source_type: str
    tool_name: Optional[str] = None
    is_reversible: bool
    decision: str
    matched_rules: List[str]
    triggered_labels: List[str]
    advisory_labels: List[str]
    encoded_content: bool
    escalate_to_copilot: bool
    text_sha256: str


class PromptScanRequest(BaseModel):
    text: str
    strictness: Optional[str] = None
    debug_mode: Optional[bool] = None


class EventScanRequest(BaseModel):
    text: str
    context: ContextInput = Field(default_factory=ContextInput)
    strictness: Optional[str] = None
    debug_mode: Optional[bool] = None


class OutputScanRequest(BaseModel):
    text: str
    system_prompt: Optional[str] = None
    context: ContextInput = Field(default_factory=lambda: ContextInput(source_type="system"))
    strictness: Optional[str] = None
    debug_mode: Optional[bool] = None
