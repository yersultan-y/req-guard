"""Hierarchical Document AST slicer for Markdown, DOCX, and PDF-extracted requirements.

Assigns stable report IDs (REQ-<CAT>-<NNN>), preserves original IDs (e.g. Ф-1, FR-01),
slices Markdown tables row-by-row with header context, handles plain-text PDF fallback lines,
and keeps HTTP status blocks paired with their JSON payload examples.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .schemas import ParsedDocument, RequirementAtom, SectionCategory

PLAIN_HEADING_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (2, re.compile(r"^(Часть\s+[A-ZА-Я]\b.*|Part\s+[A-Z]\b.*)$", re.IGNORECASE)),
    (
        3,
        re.compile(
            r"^(Общие сведения|Цели|Архитектура решения|Дизайн процесса.*|Требования к изменениям|"
            r"Sequence Diagram|Нефункциональные требования|Требования к данным|"
            r"Требования к интеграции|Требования к тестированию|Критерии при[её]мки|"
            r"Ревью требований|Блок согласующих|Общие параметры|Логика работы метода|"
            r"Особые правила|Схема|Параметры запроса|Ответ|Статусы)$",
            re.IGNORECASE,
        ),
    ),
    (
        4,
        re.compile(
            r"^(BPMN схема процесса|Функциональные требования|Тестирование требований|"
            r"Path-параметры|Query-параметры|Request body|"
            r"\d{3}\.\s+(Successful|Unsuccessful).*)$",
            re.IGNORECASE,
        ),
    ),
]

SOURCE_ID_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:\*\*)?((?:Ф|БТ|НФТ|ТД|FR|NFR|BR|UC|AC|US|REQ)[-_]?\d+(?:\.\d+)?|\d+)[.)]?(?:\*\*)?[.)]?\s+(.*)$",
    re.IGNORECASE,
)

STATUS_LINE_RE = re.compile(r"^(?:\*\*)?([1-5]\d{2})\.?(?:\*\*)?\s+(.*)$")


def classify_section(section_path: str) -> SectionCategory:
    low = section_path.lower()
    if any(
        k in low
        for k in [
            "rest api",
            "общие параметры",
            "параметры запроса",
            "логика работы метода",
            "особые правила",
            "статусы",
            "ответ",
            "request body",
            "query-параметры",
            "path-параметры",
        ]
    ):
        return "REST_API"
    if any(k in low for k in ["нефункциональные", "non-functional", "nfr", "sla"]):
        return "NFR"
    if any(k in low for k in ["функциональные требования", "functional requirement"]):
        return "FR"
    if any(k in low for k in ["критерии при", "acceptance criteria"]):
        return "ACCEPTANCE"
    if any(k in low for k in ["требования к данным", "модель данных", "data model", "data requirement"]):
        return "DATA_MODEL"
    if any(k in low for k in ["интеграц", "integration"]):
        return "INTEGRATION"
    if any(k in low for k in ["ревью требований", "чек-лист", "checklist"]):
        return "REVIEW_CHECKLIST"
    if any(k in low for k in ["согласующих", "approv"]):
        return "APPROVALS"
    if any(k in low for k in ["тестировани", "testing"]):
        return "TESTING"
    if any(k in low for k in ["дизайн", "ui", "ux", "экран"]):
        return "UI_UX"
    if any(k in low for k in ["bpmn", "sequence", "схема процесса", "схема"]):
        return "FLOW"
    if any(k in low for k in ["архитектур", "architecture"]):
        return "ARCHITECTURE"
    if any(k in low for k in ["цели", "цель", "goal", "objective"]):
        return "GOALS"
    if any(k in low for k in ["общие сведения", "паспорт", "general"]):
        return "METADATA"
    return "GENERAL"


def _cat_prefix(cat: SectionCategory) -> str:
    mapping = {
        "METADATA": "META",
        "GOALS": "GOAL",
        "ARCHITECTURE": "ARCH",
        "UI_UX": "UI",
        "FLOW": "FLOW",
        "FR": "FR",
        "NFR": "NFR",
        "DATA_MODEL": "DATA",
        "INTEGRATION": "INT",
        "TESTING": "TEST",
        "ACCEPTANCE": "AC",
        "REVIEW_CHECKLIST": "CHK",
        "APPROVALS": "APPR",
        "REST_API": "API",
        "GENERAL": "GEN",
    }
    return mapping.get(cat, "REQ")


def _detect_heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
    if m:
        return len(m.group(1)), m.group(2).strip()
    if stripped.startswith(("|", "-", "*", "{", "}", "`", "[")):
        return None
    for lvl, pat in PLAIN_HEADING_PATTERNS:
        if pat.match(stripped):
            return lvl, stripped
    return None


def _short_summary(text: str, max_len: int = 120) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    compact = re.sub(r"\*\*", "", compact)
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def _is_table_separator(line: str) -> bool:
    s = line.strip()
    return bool(s.startswith("|") and re.match(r"^\|\s*:?-{2,}", s))


def _parse_table_cells(line: str) -> list[str]:
    s = line.strip().strip("|")
    return [c.strip() for c in s.split("|")]


def slice_document(doc: ParsedDocument) -> list[RequirementAtom]:
    """Slice ParsedDocument into atomic, traceable RequirementAtom units."""
    lines = doc.lines
    heading_stack: list[tuple[int, str]] = []
    counters: dict[str, int] = defaultdict(int)
    atoms: list[RequirementAtom] = []

    def current_path() -> str:
        return " > ".join(h[1] for h in heading_stack) if heading_stack else doc.file_name

    def add_atom(
        cat: SectionCategory,
        source_id: str,
        line_start: int,
        line_end: int,
        raw_text: str,
        summary_override: str | None = None,
        is_table_row: bool = False,
    ) -> None:
        cleaned = raw_text.strip()
        if not cleaned or cleaned == "---":
            return
        prefix = _cat_prefix(cat)
        counters[prefix] += 1
        report_id = f"REQ-{prefix}-{counters[prefix]:03d}"
        atoms.append(
            RequirementAtom(
                report_id=report_id,
                source_id=source_id or "—",
                section_path=current_path(),
                category=cat,
                line_start=line_start,
                line_end=line_end,
                short_summary=_short_summary(summary_override or cleaned),
                raw_text=cleaned,
                is_table_row=is_table_row,
            )
        )

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # 1. Headings
        heading = _detect_heading(stripped)
        if heading:
            lvl, title = heading
            if re.match(r"^[1-5]\d{2}\.\s+", title):
                start_ln = i + 1
                block_lines = [stripped]
                j = i + 1
                in_code = False
                while j < n:
                    nxt = lines[j].strip()
                    if nxt.startswith("```"):
                        in_code = not in_code
                        block_lines.append(lines[j])
                        j += 1
                        continue
                    if not in_code and _detect_heading(nxt):
                        break
                    if not in_code and STATUS_LINE_RE.match(nxt) and j > i + 1 and not nxt.startswith("404"):
                        break
                    block_lines.append(lines[j])
                    j += 1
                raw_block = "\n".join(block_lines).strip()
                status_code = re.match(r"^([1-5]\d{2})", title).group(1)  # type: ignore[union-attr]
                add_atom(
                    "REST_API",
                    f"HTTP {status_code}",
                    start_ln,
                    j,
                    raw_block,
                    summary_override=f"{title}: " + re.sub(r"\s+", " ", "\n".join(block_lines[1:]))[:90],
                )
                i = j
                continue

            while heading_stack and heading_stack[-1][0] >= lvl:
                heading_stack.pop()
            heading_stack.append((lvl, title))
            i += 1
            continue

        cat = classify_section(current_path())

        # 2. Markdown tables -> row-by-row RequirementAtoms
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_start = i
            tbl_lines: list[tuple[int, str]] = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append((i + 1, lines[i].strip()))
                i += 1

            if len(tbl_lines) >= 2:
                headers = _parse_table_cells(tbl_lines[0][1])
                data_start_idx = 2 if _is_table_separator(tbl_lines[1][1]) else 1
                data_rows = tbl_lines[data_start_idx:]

                if cat == "REVIEW_CHECKLIST":
                    raw_tbl = "\n".join(ln for _, ln in tbl_lines)
                    unfilled = sum(1 for _, ln in data_rows if "Да / Нет" in ln)
                    add_atom(
                        cat,
                        "Чек-лист ревью",
                        tbl_lines[0][0],
                        tbl_lines[-1][0],
                        raw_tbl,
                        summary_override=f"Чек-лист ревью требований ({len(data_rows)} пунктов, не заполнено: {unfilled})",
                        is_table_row=True,
                    )
                elif cat == "APPROVALS":
                    raw_tbl = "\n".join(ln for _, ln in tbl_lines)
                    add_atom(
                        cat,
                        "Согласующие",
                        tbl_lines[0][0],
                        tbl_lines[-1][0],
                        raw_tbl,
                        summary_override="Таблица «Блок согласующих» (проверка заполнения ФИО и подписей)",
                        is_table_row=True,
                    )
                else:
                    for row_idx, (ln_no, row_txt) in enumerate(data_rows, start=1):
                        cells = _parse_table_cells(row_txt)
                        pairs = [
                            f"{headers[k]}: {cells[k]}"
                            for k in range(min(len(headers), len(cells)))
                            if cells[k]
                        ]
                        src_id = "—"
                        if cat == "ACCEPTANCE":
                            src_id = f"AC-{row_idx}"
                        elif cat in {"METADATA", "REST_API"} and cells and cells[0]:
                            src_id = re.sub(r"[*`]", "", cells[0])[:32]
                        add_atom(
                            cat,
                            src_id,
                            ln_no,
                            ln_no,
                            row_txt,
                            summary_override=" | ".join(pairs) if pairs else row_txt,
                            is_table_row=True,
                        )
            else:
                add_atom(cat, "—", tbl_start + 1, i, tbl_lines[0][1], is_table_row=True)
            continue

        # 3. Fenced code block
        if stripped.startswith("```"):
            start_ln = i + 1
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            add_atom(cat, "Код/Схема", start_ln, i, "\n".join(code_lines))
            continue

        # 4. Bulleted / numbered / explicitly ID'd requirement lines
        m_id = SOURCE_ID_RE.match(stripped)
        if m_id or stripped.startswith(("- ", "* ", "• ")):
            start_ln = i + 1
            src_id = m_id.group(1).rstrip(".") if m_id else "—"
            block = [stripped]
            i += 1
            while i < n and lines[i].startswith(("  ", "\t")) and lines[i].strip():
                block.append(lines[i].strip())
                i += 1
            add_atom(cat, src_id, start_ln, i, " ".join(block))
            continue

        # 5. Inline HTTP status definition line
        m_st = STATUS_LINE_RE.match(stripped)
        if m_st and cat == "REST_API":
            add_atom(cat, f"HTTP {m_st.group(1)}", i + 1, i + 1, stripped)
            i += 1
            continue

        # 6. Plain-text PDF table rows (e.g. from pypdf fallback where pipes are absent)
        if cat == "REST_API" and re.match(
            r"^(Description|REST type|Authorization|Controller|URL type|Request URL|CURL|Swagger|"
            r"Gitlab project|Framework|Author|Developer|cardId|amount|enabled|result|message)\b",
            stripped,
        ):
            start_ln = i + 1
            tok = stripped.split()[0]
            add_atom(cat, tok[:32], start_ln, start_ln, stripped, is_table_row=True)
            i += 1
            continue

        # 7. Regular paragraph (also splits plain-text checklist/approval sections cleanly)
        start_ln = i + 1
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith(("|", "```", "- ", "* ", "• "))
                or _detect_heading(nxt)
                or SOURCE_ID_RE.match(nxt)
                or (cat == "REST_API" and STATUS_LINE_RE.match(nxt))
                or (
                    cat == "REST_API"
                    and re.match(
                        r"^(Description|REST type|Authorization|Controller|URL type|Request URL|CURL|Swagger|"
                        r"cardId|amount|enabled|result|message)\b",
                        nxt,
                    )
                )
            ):
                break
            para_lines.append(nxt)
            i += 1
        add_atom(cat, "—", start_ln, i, "\n".join(para_lines))

    return atoms
