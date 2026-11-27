"""7-Stage Hybrid Requirements Verification Orchestrator."""

from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path

from . import get_agent_version
from .grounder import verify_and_ground_defects
from .llm_client import ResilientLLMClient
from .parser import parse_document
from .prompts import (
    SYSTEM_INSTRUCTION,
    build_immutable_prefix,
    build_pass1_fact_ledger_prompt,
    build_pass2_atomic_prompt,
    build_pass3_cross_prompt,
    build_pass4_critic_and_questions_prompt,
)
from .rules_engine import run_deterministic_linter
from .schemas import (
    AtomicAuditBatchOutput,
    AuditReport,
    ClarifyingQuestion,
    CrossAuditOutput,
    CriticVerificationOutput,
    FactLedger,
    RawDefect,
    TelemetryInfo,
)
from .scoring import compute_readiness_score, sort_and_number_defects
from .slicer import slice_document


def _deduplicate_defects(defects: list[RawDefect]) -> list[RawDefect]:
    seen: dict[tuple[str, str], RawDefect] = {}
    sev_order = {"Blocker": 0, "Critical": 1, "Major": 2, "Minor": 3}

    for d in defects:
        norm_title = re.sub(r"[^а-яa-z0-9]+", " ", d.title.lower()).strip()[:64]
        key = (d.req_id, d.rule_code if d.rule_code else norm_title)
        if key not in seen:
            seen[key] = d
        else:
            existing = seen[key]
            if sev_order.get(d.severity, 9) < sev_order.get(existing.severity, 9):
                seen[key] = d
    return list(seen.values())


def _offline_clarifying_questions(defects: list[RawDefect]) -> list[ClarifyingQuestion]:
    questions: list[ClarifyingQuestion] = []
    role_by_scope = {
        "API_CONTRACT": "Backend / Процессинг",
        "CONTRADICTION": "Системный аналитик",
        "FINTECH_GAP": "Product Owner",
        "TEMPLATE": "QA",
        "INDIVIDUAL": "Системный аналитик",
        "SET": "Системный аналитик",
    }
    prio_by_sev = {"Blocker": "P0", "Critical": "P0", "Major": "P1", "Minor": "P2"}

    for idx, d in enumerate(defects[:12], start=1):
        role = role_by_scope.get(d.scope, "Системный аналитик")
        if "403" in d.title or "GET" in d.title or "авториз" in d.title.lower():
            role = "Информационная безопасность"
        req_ids = [d.req_id] + [r for r in d.related_req_ids if r != d.req_id]
        questions.append(
            ClarifyingQuestion(
                question_id=f"Q-{idx:02d}",
                role=role,  # type: ignore[arg-type]
                req_ids=req_ids,
                priority=prio_by_sev.get(d.severity, "P1"),  # type: ignore[arg-type]
                question=f"Как устранить выявленное несоответствие «{d.title}»?",
                business_or_tech_risk=d.failure_scenario or d.explanation,
                proposed_default=d.suggested_fix,
            )
        )
    return questions


def run_audit(
    input_path: str | Path,
    provider: str = "gemini",
    preferred_model: str | None = None,
    use_cache: bool = True,
    offline: bool = False,
    progress_cb=None,
) -> AuditReport:
    t0 = time.perf_counter()

    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    notify("Стадия 1/7: Парсинг и нормализация документа...")
    doc = parse_document(input_path)

    notify("Стадия 2/7: Построение Document AST и нарезка требований...")
    atoms = slice_document(doc)

    notify("Стадия 3/7: Детерминированный статический линтер (Ru-QuARS, REST RFC 9110/OWASP, FinTech)...")
    linter_res = run_deterministic_linter(doc, atoms)

    fact_ledger = FactLedger()
    candidate_defects: list[RawDefect] = list(linter_res.defects)
    dropped_fp: list[str] = []
    clarifying_questions: list[ClarifyingQuestion] = []
    llm_client: ResilientLLMClient | None = None

    if not offline:
        llm_client = ResilientLLMClient(
            provider=provider,
            preferred_model=preferred_model,
            use_cache=use_cache,
        )
        immutable_prefix = build_immutable_prefix(atoms)

        notify("Стадия 4/7: LLM Проход 1 — Извлечение Fact Ledger (сущности, типы, лимиты, API)...")
        diagram_b64 = [img.png_bytes_b64 for img in doc.diagram_pages if img.png_bytes_b64]
        fact_ledger, _ = llm_client.call_structured(
            stage_name="pass1_fact_ledger",
            doc_sha=doc.sha256,
            system_instruction=SYSTEM_INSTRUCTION,
            immutable_prefix=immutable_prefix,
            stage_prompt=build_pass1_fact_ledger_prompt(bool(diagram_b64)),
            schema_cls=FactLedger,
            thinking_override="LOW",
            prefer_fast=True,
            images_b64=diagram_b64,
        )

        notify("Стадия 5/7: LLM Проход 2 — Проверка каждого требования (ISO/IEC/IEEE 29148 §5.2.5)...")
        auditable_atoms = [
            a for a in atoms if a.category not in {"METADATA", "REVIEW_CHECKLIST", "APPROVALS"}
        ]
        batch_size = 45
        for b_idx in range(0, len(auditable_atoms), batch_size):
            batch = auditable_atoms[b_idx : b_idx + batch_size]
            batch_out, _ = llm_client.call_structured(
                stage_name=f"pass2_atomic_b{b_idx // batch_size + 1}",
                doc_sha=doc.sha256,
                system_instruction=SYSTEM_INSTRUCTION,
                immutable_prefix=immutable_prefix,
                stage_prompt=build_pass2_atomic_prompt(batch, linter_res.defects),
                schema_cls=AtomicAuditBatchOutput,
                thinking_override="MEDIUM",
                prefer_fast=True,
            )
            for d in batch_out.defects:
                d.source_engine = "llm_atomic"
                candidate_defects.append(d)

        notify("Стадия 6/7: LLM Проход 3 — Поиск межраздельных противоречий и FinTech-пробелов (ISO 29148 §5.2.6)...")
        cross_out, _ = llm_client.call_structured(
            stage_name="pass3_cross_audit",
            doc_sha=doc.sha256,
            system_instruction=SYSTEM_INSTRUCTION,
            immutable_prefix=immutable_prefix,
            stage_prompt=build_pass3_cross_prompt(fact_ledger, linter_res.defects),
            schema_cls=CrossAuditOutput,
            thinking_override="MEDIUM",
            prefer_fast=False,
        )
        for d in cross_out.contradictions:
            d.scope = "CONTRADICTION"
            d.source_engine = "llm_cross"
            candidate_defects.append(d)
        for d in cross_out.set_defects:
            d.source_engine = "llm_cross"
            candidate_defects.append(d)

        notify("Стадия 7/7: LLM Проход 4 — Adversarial Critic, подавление FP, Quote Grounding и скоринг...")
        total_before_critic = len(candidate_defects)
        critic_out, _ = llm_client.call_structured(
            stage_name="pass4_critic_questions",
            doc_sha=doc.sha256,
            system_instruction=SYSTEM_INSTRUCTION,
            immutable_prefix=immutable_prefix,
            stage_prompt=build_pass4_critic_and_questions_prompt(candidate_defects),
            schema_cls=CriticVerificationOutput,
            thinking_override="MEDIUM",
            prefer_fast=False,
        )
        post_critic_defects = critic_out.verified_defects
        dropped_fp = critic_out.dropped_false_positives
        clarifying_questions = critic_out.clarifying_questions
        for idx, q in enumerate(clarifying_questions, start=1):
            q.question_id = f"Q-{idx:02d}"
    else:
        notify("Режим --offline: пропуск LLM-стадий (4–7), используется детерминированный линтер (0 токенов)...")
        total_before_critic = len(candidate_defects)
        post_critic_defects = candidate_defects
        clarifying_questions = _offline_clarifying_questions(post_critic_defects)

    grounded_defects, dropped_ungrounded, grounding_rate = verify_and_ground_defects(
        doc, atoms, post_critic_defects
    )
    deduped_defects = _deduplicate_defects(grounded_defects)
    final_defects = sort_and_number_defects(deduped_defects, atoms)

    score_result = compute_readiness_score(
        atoms=atoms,
        defects=final_defects,
        template_completeness=linter_res.template_completeness,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    telemetry = TelemetryInfo(
        run_timestamp=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        agent_version=get_agent_version(),
        mode="offline (deterministic-only)" if offline else f"hybrid ({provider})",
        models_used=llm_client.stats.models_used if llm_client else ["deterministic-linter-only"],
        llm_calls=llm_client.stats.llm_calls if llm_client else 0,
        cache_hits=llm_client.stats.cache_hits if llm_client else 0,
        input_tokens=llm_client.stats.input_tokens if llm_client else 0,
        output_tokens=llm_client.stats.output_tokens if llm_client else 0,
        elapsed_seconds=elapsed,
        quote_grounding_rate=grounding_rate,
        total_candidates_before_critic=total_before_critic,
        dropped_ungrounded_count=len(dropped_ungrounded),
        dropped_fp_count=len(dropped_fp),
        fallback_events=llm_client.stats.fallback_events if llm_client else [],
    )

    return AuditReport(
        document=doc,
        requirements=atoms,
        fact_ledger=fact_ledger,
        defects=final_defects,
        clarifying_questions=clarifying_questions,
        score=score_result,
        telemetry=telemetry,
        dropped_ungrounded=dropped_ungrounded,
        dropped_false_positives=dropped_fp,
        template_findings_summary=linter_res.template_summary,
    )
