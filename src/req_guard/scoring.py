"""Deterministic Readiness Score (0-100) and CI/CD Go/No-Go Quality Gate."""

from __future__ import annotations

import math
from collections import Counter

from .schemas import RawDefect, ReadinessScoreResult, RequirementAtom, Verdict

SEVERITY_WEIGHTS = {
    "Blocker": 10.0,
    "Critical": 4.0,
    "Major": 1.5,
    "Minor": 0.5,
}

SEVERITY_RANK = {"Blocker": 0, "Critical": 1, "Major": 2, "Minor": 3}


def compute_readiness_score(
    atoms: list[RequirementAtom],
    defects: list[RawDefect],
    template_completeness: float,
) -> ReadinessScoreResult:
    substantive_cats = {
        "GOALS",
        "ARCHITECTURE",
        "UI_UX",
        "FLOW",
        "FR",
        "NFR",
        "DATA_MODEL",
        "INTEGRATION",
        "ACCEPTANCE",
        "REST_API",
        "GENERAL",
    }
    n_req = sum(1 for a in atoms if a.category in substantive_cats)
    n_eff = max(n_req, 10)

    sev_counts = {"Blocker": 0, "Critical": 0, "Major": 0, "Minor": 0}
    crit_counter: Counter[str] = Counter()

    for d in defects:
        sev_counts[d.severity] = sev_counts.get(d.severity, 0) + 1
        crit_counter[d.criterion] += 1

    weighted = sum(SEVERITY_WEIGHTS[k] * v for k, v in sev_counts.items())
    density = weighted / n_eff
    c_tpl = max(0.0, min(1.0, template_completeness))

    s_raw = 100.0 * math.exp(-0.5 * density) * (0.85 + 0.15 * c_tpl)
    blocker_cap = sev_counts["Blocker"] >= 1
    s_final = min(s_raw, 59.0) if blocker_cap else s_raw

    verdict: Verdict
    if sev_counts["Blocker"] >= 1 or sev_counts["Critical"] >= 4 or s_final < 60.0:
        verdict = "NO-GO"
        exit_code = 2
    elif sev_counts["Critical"] >= 1 or s_final < 80.0:
        verdict = "CONDITIONAL GO"
        exit_code = 1
    else:
        verdict = "GO"
        exit_code = 0

    return ReadinessScoreResult(
        score=round(s_final, 1),
        raw_score=round(s_raw, 1),
        verdict=verdict,
        exit_code=exit_code,
        n_requirements=n_req,
        n_effective=n_eff,
        weighted_defects=round(weighted, 2),
        defect_density=round(density, 3),
        template_completeness=round(c_tpl, 3),
        blocker_cap_applied=blocker_cap,
        counts_by_severity=sev_counts,
        counts_by_criterion=dict(crit_counter.most_common()),
    )


def sort_and_number_defects(defects: list[RawDefect], atoms: list[RequirementAtom]) -> list[RawDefect]:
    """Canonical deterministic ordering and ID assignment (DEF-001, DEF-002, ...)."""
    atom_order = {a.report_id: idx for idx, a in enumerate(atoms)}
    ordered = sorted(
        defects,
        key=lambda d: (
            SEVERITY_RANK.get(d.severity, 9),
            atom_order.get(d.req_id, 99999),
            d.req_id,
            d.standard_ref,
            d.title,
        ),
    )
    for idx, d in enumerate(ordered, start=1):
        d.defect_id = f"DEF-{idx:03d}"
    return ordered
