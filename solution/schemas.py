from typing import List, Literal, Optional, Dict, Any
from pydantic import BaseModel, Field


class TicketInput(BaseModel):
    ticket_id: str
    created_at: str
    client_id: str
    priority: Optional[Literal["P1", "P2", "P3", "P4"]] = None
    module: Optional[str] = None
    subject: str
    description: str
    attachments_text: Optional[str] = None


class SolvableByAI(BaseModel):
    value: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., max_length=400)


class ClarityAssessment(BaseModel):
    is_clear: bool
    missing_information: List[str] = Field(default_factory=list)
    suggested_rewrite: Optional[str] = None


class Classification(BaseModel):
    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]


class PublicSolution(BaseModel):
    summary: str
    steps: List[str]
    audience: Literal["client", "functional", "support", "developer"]


class TechnicalSolution(BaseModel):
    root_cause_hypothesis: str
    fix_steps: List[str]
    affected_components: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    source_type: Literal["ticket", "module_note"]
    id: str
    relevance: float = Field(..., ge=0.0, le=1.0)
    quote: Optional[str] = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


class TicketPrediction(BaseModel):
    ticket_id: str
    solvable_by_ai: SolvableByAI
    clarity: ClarityAssessment
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Optional[PublicSolution] = None
    technical_solution: Optional[TechnicalSolution] = None
    citations: List[Citation] = Field(default_factory=list)
    similar_ticket_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    telemetry: Telemetry
    debug: Optional[Dict[str, Any]] = None


class CitedQuoteItem(BaseModel):
    source_id: str
    quote: str


class LLMAnalysisOutput(BaseModel):
    solvable_by_ai_value: bool
    solvable_by_ai_reason: str
    is_clear: bool
    missing_information: List[str]
    suggested_rewrite: Optional[str]
    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
    requires_technical_team: bool
    public_summary: Optional[str]
    public_steps: List[str]
    public_audience: Literal["client", "functional", "support", "developer"]
    tech_root_cause: Optional[str]
    tech_fix_steps: List[str]
    tech_affected_components: List[str]
    cited_source_ids: List[str]
    cited_quotes: List[CitedQuoteItem] = Field(default_factory=list)
    llm_reasoning_quality: float = Field(..., ge=0.0, le=1.0)
