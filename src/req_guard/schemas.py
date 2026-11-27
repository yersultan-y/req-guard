"""Pydantic v2 schemas for Requirements AST, Fact Ledger, Audit Findings, and Report Data.

All LLM response schemas are intentionally flat (<= 2 nesting levels) without recursion
to guarantee 100% compatibility with Gemini Structured Outputs JSON Schema compilation.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

Severity = Literal["Blocker", "Critical", "Major", "Minor"]
Verdict = Literal["GO", "CONDITIONAL GO", "NO-GO"]
SectionCategory = Literal[
    "METADATA",
    "GOALS",
    "ARCHITECTURE",
    "UI_UX",
    "FLOW",
    "FR",
    "NFR",
    "DATA_MODEL",
    "INTEGRATION",
    "TESTING",
    "ACCEPTANCE",
    "REVIEW_CHECKLIST",
    "APPROVALS",
    "REST_API",
    "GENERAL",
]
ClarifyingRole = Literal[
    "Product Owner",
    "Системный аналитик",
    "Backend / Процессинг",
    "Информационная безопасность",
    "QA",
]


class PageImage(BaseModel):
    page_number: int
    reason: str
    png_bytes_b64: str = ""


class ParsedDocument(BaseModel):
    file_name: str
    file_path: str
    file_format: str
    sha256: str
    parser_used: str
    page_count: int = 1
    normalized_text: str
    lines: list[str]
    diagram_pages: list[PageImage] = Field(default_factory=list)
    parse_warnings: list[str] = Field(default_factory=list)


class RequirementAtom(BaseModel):
    report_id: str = Field(description="Присвоенный агентом стабильный ID, например REQ-FR-001")
    source_id: str = Field(description="Исходный ID из документа (например Ф-1) или '—'")
    section_path: str = Field(description="Путь раздела в документе")
    category: SectionCategory
    line_start: int
    line_end: int
    short_summary: str
    raw_text: str
    is_table_row: bool = False


class NumericInvariant(BaseModel):
    entity: str
    metric: str
    operator: str
    value: str
    unit: str
    condition: str
    req_id: str


class DataFieldFact(BaseModel):
    field_name: str
    layer: str = Field(description="UI | API_REQ | API_RESP | DB | EVENT | LOGIC")
    data_type: str
    mandatory: str
    constraints: str
    req_id: str


class HttpContractFact(BaseModel):
    method: str
    path: str
    auth: str
    status_code: str
    response_shape: str
    trigger_condition: str
    req_id: str


class StateRuleFact(BaseModel):
    entity: str
    trigger: str
    rule_summary: str
    req_id: str


class FactLedger(BaseModel):
    numeric_invariants: list[NumericInvariant] = Field(default_factory=list)
    data_fields: list[DataFieldFact] = Field(default_factory=list)
    http_contracts: list[HttpContractFact] = Field(default_factory=list)
    state_rules: list[StateRuleFact] = Field(default_factory=list)
    diagram_observations: list[str] = Field(default_factory=list)


class RawDefect(BaseModel):
    defect_id: str = Field(default="", description="Заполняется программно")
    req_id: str = Field(description="ID требования из карты нарезки (например REQ-FR-001) или SET")
    related_req_ids: list[str] = Field(default_factory=list, description="Связанные ID при противоречии")
    scope: Literal["INDIVIDUAL", "SET", "CONTRADICTION", "API_CONTRACT", "FINTECH_GAP", "TEMPLATE"] = "INDIVIDUAL"
    standard_ref: str = Field(description="Например ISO 29148 §5.2.5 (C3 Unambiguous) или RFC 9110 §9.3.1")
    criterion: str = Field(description="Краткое название критерия на русском")
    severity: Severity
    title: str
    quote: str = Field(description="Дословная цитата из документа; для отсутствующего раздела — ссылка на раздел")
    secondary_quote: str = Field(default="", description="Вторая дословная цитата при противоречии")
    explanation: str = Field(description="Конкретное обоснование с привязкой к тексту")
    failure_scenario: str = Field(default="", description="Сценарий сбоя в разработке, тестировании или продакшене")
    suggested_fix: str = Field(description="Готовая проверяемая формулировка или конкретное исправление")
    source_engine: str = Field(default="llm", description="linter | llm_atomic | llm_cross | hybrid_verified")
    grounding_status: str = Field(default="pending", description="verified_exact | verified_fuzzy | missing_artifact | dropped")
    location_hint: str = Field(default="", description="Раздел и номера строк")
    rule_code: str = Field(default="", description="Код правила линтера или кластера")


class AtomicAuditBatchOutput(BaseModel):
    defects: list[RawDefect] = Field(default_factory=list)


class CrossAuditOutput(BaseModel):
    contradictions: list[RawDefect] = Field(default_factory=list)
    set_defects: list[RawDefect] = Field(default_factory=list)


class ClarifyingQuestion(BaseModel):
    question_id: str = Field(default="")
    role: ClarifyingRole
    req_ids: list[str] = Field(default_factory=list)
    priority: Literal["P0", "P1", "P2"]
    question: str
    business_or_tech_risk: str
    proposed_default: str


class CriticVerificationOutput(BaseModel):
    verified_defects: list[RawDefect] = Field(default_factory=list)
    dropped_false_positives: list[str] = Field(default_factory=list)
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)


class ReadinessScoreResult(BaseModel):
    score: float
    raw_score: float
    verdict: Verdict
    exit_code: int
    n_requirements: int
    n_effective: int
    weighted_defects: float
    defect_density: float
    template_completeness: float
    blocker_cap_applied: bool
    counts_by_severity: dict[str, int]
    counts_by_criterion: dict[str, int]


class TelemetryInfo(BaseModel):
    run_timestamp: str
    agent_version: str
    mode: str
    models_used: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0
    quote_grounding_rate: float = 100.0
    total_candidates_before_critic: int = 0
    dropped_ungrounded_count: int = 0
    dropped_fp_count: int = 0
    fallback_events: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    document: ParsedDocument
    requirements: list[RequirementAtom]
    fact_ledger: FactLedger
    defects: list[RawDefect]
    clarifying_questions: list[ClarifyingQuestion]
    score: ReadinessScoreResult
    telemetry: TelemetryInfo
    dropped_ungrounded: list[dict] = Field(default_factory=list)
    dropped_false_positives: list[str] = Field(default_factory=list)
    template_findings_summary: list[str] = Field(default_factory=list)
