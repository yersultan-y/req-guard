"""Jinja2 Russian Markdown report renderer & structured JSON exporter."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from .schemas import AuditReport, ClarifyingQuestion, RawDefect

ROLE_ORDER = [
    "Product Owner",
    "Системный аналитик",
    "Backend / Процессинг",
    "Информационная безопасность",
    "QA",
]


def _build_coverage_rows(report: AuditReport) -> list[dict]:
    by_req: dict[str, list[RawDefect]] = {}
    for d in report.defects:
        by_req.setdefault(d.req_id, []).append(d)
        for rel in d.related_req_ids:
            by_req.setdefault(rel, []).append(d)

    rows: list[dict] = []
    for req in report.requirements:
        linked = by_req.get(req.report_id, [])
        if not linked:
            status = "OK"
            ids_str = "—"
        else:
            sevs = {d.severity for d in linked}
            if "Blocker" in sevs:
                status = "BLOCKER"
            elif "Critical" in sevs:
                status = "CRITICAL"
            elif "Major" in sevs:
                status = "MAJOR"
            else:
                status = "MINOR"
            unique_ids = list(OrderedDict.fromkeys(d.defect_id for d in linked))
            ids_str = ", ".join(unique_ids)
        rows.append(
            {
                "report_id": req.report_id,
                "source_id": req.source_id,
                "status": status,
                "defect_ids": ids_str,
            }
        )
    return rows


def render_markdown_report(report: AuditReport) -> str:
    tmpl_dir = Path(__file__).resolve().parent / "templates"
    env = Environment(
        loader=FileSystemLoader(str(tmpl_dir)),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("report.md.j2")

    critical_defects = [d for d in report.defects if d.severity in {"Blocker", "Critical"}]
    blocker_defects = [d for d in report.defects if d.severity == "Blocker"]
    only_critical_defects = [d for d in report.defects if d.severity == "Critical"]

    individual_defects = [d for d in report.defects if d.scope == "INDIVIDUAL"]
    contradiction_defects = [d for d in report.defects if d.scope == "CONTRADICTION"]
    api_defects = [d for d in report.defects if d.scope == "API_CONTRACT"]
    gap_defects = [d for d in report.defects if d.scope in {"FINTECH_GAP", "SET"}]
    template_defects = [d for d in report.defects if d.scope == "TEMPLATE"]

    questions_by_role: dict[str, list[ClarifyingQuestion]] = OrderedDict()
    for role in ROLE_ORDER:
        items = [q for q in report.clarifying_questions if q.role == role]
        if items:
            questions_by_role[role] = items
    for q in report.clarifying_questions:
        if q.role not in questions_by_role:
            questions_by_role.setdefault(q.role, []).append(q)

    return template.render(
        report=report,
        critical_defects=critical_defects,
        blocker_defects=blocker_defects,
        only_critical_defects=only_critical_defects,
        individual_defects=individual_defects,
        contradiction_defects=contradiction_defects,
        api_defects=api_defects,
        gap_defects=gap_defects,
        template_defects=template_defects,
        coverage_rows=_build_coverage_rows(report),
        questions_by_role=questions_by_role,
    )


def write_report_files(
    report: AuditReport,
    output_md_path: str | Path,
    output_json_path: str | Path | None = None,
) -> Path:
    md_path = Path(output_md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    if output_json_path is not None:
        jp = Path(output_json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        dump = report.model_dump(mode="json")
        for img in dump.get("document", {}).get("diagram_pages", []):
            img["png_bytes_b64"] = f"<omitted {len(img.get('png_bytes_b64', ''))} b64 chars>"
        jp.write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")

    return md_path
