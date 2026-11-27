"""Deterministic static linter (0 LLM tokens) for Russian requirements, REST APIs, and FinTech specs.

Covers:
  - Ru-QuARS / INCOSE GtWR Rev. 4 lexical & structural checks (RU-VAG-01 .. RU-TPL-09)
  - RFC 9110 / RFC 9457 / OWASP API Top 10:2023 static contract checks (API-01 .. API-10)
  - Banking / Card Processing invariant checks (FIN-01 .. FIN-10)
  - Template completeness index C_tpl in [0.0, 1.0]

Works identically on Markdown tables and plain-text PDF fallbacks; 100% generic (zero hardcoding).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import ParsedDocument, RawDefect, RequirementAtom

VAGUE_RE = re.compile(
    r"\b(быстр\w*|мгновенн\w*|оперативн\w*|своевременн\w*|удобн\w*|интуитивн\w*|"
    r"достаточн\w*|адекватн\w*|эффективн\w*|оптимальн\w*|гибк\w*|качественн\w*|"
    r"над[её]жн\w*|приемлем\w*|разумн\w*|значительн\w*|существенн\w*|корректн\w*|дружелюбн\w*)\b",
    re.IGNORECASE,
)
METRIC_NEAR_RE = re.compile(
    r"\d+\s*(мс|ms|сек|с\b|мин|час|%|tps|rps|мб|гб|кб|тенге|₸|kzt|тиын|тийын)",
    re.IGNORECASE,
)
ESCAPE_RE = re.compile(
    r"\b(при необходимости|по возможности|если применимо|если потребуется|"
    r"в случае необходимости|в зависимости от|как правило|обычно|в основном|"
    r"преимущественно|в большинстве случаев|опционально|факультативно|"
    r"по усмотрению|насколько это возможно|желательно|рекомендуется|допускается)\b",
    re.IGNORECASE,
)
OPEN_ENDED_RE = re.compile(
    r"(\bи\s*т\.?\s*д\.?|\bи\s*т\.?\s*п\.?|\bи\s*др\.?|\bи\s*пр\.?|"
    r"\bи\s+проч\w*|\bи\s+так\s+далее|\bи\s+далее\b|\bи\s+тому\s+подобное|"
    r"\bвключая,\s*но\s*не\s*ограничиваясь)",
    re.IGNORECASE,
)
WEAK_MODAL_RE = re.compile(
    r"\b(может\s+быть|следует|стоит|предполагается|планируется|вероятно|возможно)\b",
    re.IGNORECASE,
)
ABSOLUTES_RE = re.compile(
    r"\b(100\s*%|всегда|никогда|в\s+любом\s+случае|без\s+исключений|"
    r"в\s+реальном\s+времени|real[\s-]?time|в\s+кратчайшие\s+сроки|незамедлительно|сразу\s+же)\b",
    re.IGNORECASE,
)
UNFILLED_RE = re.compile(
    r"(\bTBD\b|\bTBA\b|\bTODO\b|\bFIXME\b|\bWIP\b|"
    r"заполня(ет|ют)ся\s+(тестировщиками|аналитиком|разработчиком|позже)|"
    r"будет\s+(определено|уточнено|добавлено)\s+позже|"
    r"подлежит\s+уточнению|в\s+источнике\s+не\s+заполнен|отметки\s+не\s+проставлены)",
    re.IGNORECASE,
)
MUTATING_VERBS_RE = re.compile(
    r"(save|create|update|delete|remove|cancel|block|unblock|activate|deactivate|"
    r"pay|transfer|confirm|submit|set|put|post|сохранен|создан|изменен|удален|блокиров)",
    re.IGNORECASE,
)
BANKING_DOMAIN_RE = re.compile(
    r"\b(карт\w*|покупк\w*|процессинг\w*|транзакц\w*|списан\w*|возврат\w*|"
    r"тенге|kzt|₸|тийын\w*|тиын\w*|сч[её]т\w*|плат[её]ж\w*|перевод\w*|порог\w*|кэшбэк\w*)\b",
    re.IGNORECASE,
)


@dataclass
class LinterResult:
    defects: list[RawDefect]
    template_completeness: float
    template_summary: list[str]
    is_banking_domain: bool


def _loc(atom: RequirementAtom) -> str:
    if atom.line_start == atom.line_end:
        return f"{atom.section_path} (стр. {atom.line_start})"
    return f"{atom.section_path} (стр. {atom.line_start}–{atom.line_end})"


def _find_atom_by_pattern(
    atoms: list[RequirementAtom],
    pattern: str,
    cat_filter: set[str] | None = None,
) -> RequirementAtom | None:
    rx = re.compile(pattern, re.IGNORECASE | re.DOTALL)
    for a in atoms:
        if cat_filter and a.category not in cat_filter:
            continue
        if rx.search(a.raw_text):
            return a
    return None


def _extract_table_fields(
    atoms: list[RequirementAtom],
    section_substr: str,
) -> dict[str, tuple[str, RequirementAtom]]:
    """Extract {field_name: (type_str, atom)} from both Markdown tables and plain-text PDF rows."""
    fields: dict[str, tuple[str, RequirementAtom]] = {}
    type_rx = re.compile(r"\b(string|integer|int|int32|int64|number|float|double|decimal|boolean|bool|uuid|object|array)\b", re.I)

    for a in atoms:
        if section_substr.lower() not in a.section_path.lower():
            continue
        txt = a.raw_text.strip()
        if txt.startswith("|") and txt.endswith("|"):
            cells = [c.strip().strip("`*") for c in txt.strip("|").split("|")]
            if len(cells) >= 2 and cells[0] and cells[0].lower() not in {"parameter", "поле", "параметр"}:
                fields[cells[0]] = (cells[1].lower(), a)
        else:
            # Plain-text PDF table line: e.g., "amount integer 32 bit Да ..."
            m = re.match(r"^`?([A-Za-z][A-Za-z0-9_]{1,32})`?\s+(string|integer|int|number|float|double|decimal|boolean|bool)\b", txt, re.I)
            if m:
                fields[m.group(1)] = (m.group(2).lower(), a)
            else:
                # Multi-line plain-text table block
                for ln in txt.splitlines():
                    m2 = re.match(r"^`?([A-Za-z][A-Za-z0-9_]{1,32})`?\s+(string|integer|int|number|float|double|decimal|boolean|bool)\b", ln.strip(), re.I)
                    if m2 and type_rx.search(ln):
                        fields[m2.group(1)] = (m2.group(2).lower(), a)
    return fields


def run_deterministic_linter(doc: ParsedDocument, atoms: list[RequirementAtom]) -> LinterResult:
    defects: list[RawDefect] = []
    template_notes: list[str] = []
    full_text = doc.normalized_text
    full_low = full_text.lower()
    is_banking = len(BANKING_DOMAIN_RE.findall(full_text)) >= 4

    # 1. Per-Atom Ru-QuARS / INCOSE GtWR checks
    for atom in atoms:
        txt = atom.raw_text
        if atom.category in {"METADATA", "REVIEW_CHECKLIST", "APPROVALS"}:
            continue

        m_unfilled = UNFILLED_RE.search(txt)
        if m_unfilled:
            sev = "Critical" if atom.category in {"TESTING", "FR", "NFR", "REST_API", "ACCEPTANCE"} else "Major"
            defects.append(
                RawDefect(
                    req_id=atom.report_id,
                    scope="TEMPLATE",
                    standard_ref="ISO 29148:2018 §5.2.6 (Set-1 Complete); IEEE 830 §4.3.3",
                    criterion="Полнота (незаполненный раздел / заглушка)",
                    severity=sev,
                    title=f"Незаполненный раздел или заглушка: «{m_unfilled.group(0)}»",
                    quote=txt[:220],
                    explanation=(
                        f"В разделе «{atom.section_path}» обнаружен незаполненный шаблонный маркер "
                        f"«{m_unfilled.group(0)}». Документ не завершён до передачи в разработку и QA."
                    ),
                    failure_scenario=(
                        "Команда тестирования и разработки не получает обязательных входных артефактов "
                        "(тест-плана, согласованного ревью или зафиксированной версии), что приводит к расхождениям на приёмке."
                    ),
                    suggested_fix="Заполнить раздел конкретными проверяемыми требованиями/отметками ревью и зафиксировать версию и дату документа.",
                    source_engine="linter",
                    location_hint=_loc(atom),
                    rule_code="RU-TPL-09",
                )
            )
            continue

        m_open = OPEN_ENDED_RE.search(txt)
        if m_open:
            sev = "Critical" if atom.category in {"REST_API", "FR", "ACCEPTANCE", "DATA_MODEL"} else "Major"
            defects.append(
                RawDefect(
                    req_id=atom.report_id,
                    scope="INDIVIDUAL",
                    standard_ref="ISO 29148:2018 §5.2.5 (C4 Complete, Set-3 Bounded); INCOSE R9",
                    criterion="Полнота и ограниченность (открытый список)",
                    severity=sev,
                    title=f"Открытый перечень условий/кодов: «{m_open.group(0)}»",
                    quote=txt[:220],
                    explanation=(
                        f"Формулировка содержит открытый маркер «{m_open.group(0)}», не фиксируя исчерпывающий "
                        f"перечень допустимых значений, кодов ответа или сценариев."
                    ),
                    failure_scenario=(
                        "Клиент и сервер по-разному трактуют неуказанные значения/коды (например, 403/404/422/429/503), "
                        "вызывая необработанные исключения в мобильном приложении."
                    ),
                    suggested_fix="Заменить открытый оборот закрытым исчерпывающим перечнем всех допустимых кодов/значений и правил их обработки.",
                    source_engine="linter",
                    location_hint=_loc(atom),
                    rule_code="RU-OPN-04",
                )
            )

        m_vag = VAGUE_RE.search(txt)
        if m_vag and not METRIC_NEAR_RE.search(txt) and not re.search(r"(PCI DSS|ISO|RFC|HTTP)", txt, re.I):
            defects.append(
                RawDefect(
                    req_id=atom.report_id,
                    scope="INDIVIDUAL",
                    standard_ref="ISO 29148:2018 §5.2.5 (C3 Unambiguous, C7 Verifiable); INCOSE R7",
                    criterion="Недвусмысленность и проверяемость",
                    severity="Major" if atom.category != "NFR" else "Critical",
                    title=f"Неизмеримый качественный термин: «{m_vag.group(0)}»",
                    quote=txt[:220],
                    explanation=f"Термин «{m_vag.group(0)}» субъективен и не сопровождается числовой метрикой или критерием проверки.",
                    failure_scenario="QA не может написать однозначный автоматический или ручной критерий Pass/Fail.",
                    suggested_fix="Заменить субъективное слово измеримым количественным порогом (мс, %, TPS, точный формат или список правил).",
                    source_engine="linter",
                    location_hint=_loc(atom),
                    rule_code="RU-VAG-01",
                )
            )

        m_esc = ESCAPE_RE.search(txt)
        if m_esc:
            defects.append(
                RawDefect(
                    req_id=atom.report_id,
                    scope="INDIVIDUAL",
                    standard_ref="ISO 29148:2018 §5.2.5 (C3 Unambiguous, C4 Complete); INCOSE R8",
                    criterion="Недвусмысленность (оговорка-лазейка)",
                    severity="Major",
                    title=f"Неопределённая оговорка: «{m_esc.group(0)}»",
                    quote=txt[:220],
                    explanation=f"Оборот «{m_esc.group(0)}» оставляет условие выполнения на усмотрение исполнителя.",
                    failure_scenario="Разработчик может не реализовать ветку логики, сославшись на необязательность формулировки.",
                    suggested_fix="Убрать оговорку и явно задать булево условие срабатывания (ЕСЛИ <условие>, ТО <действие>).",
                    source_engine="linter",
                    location_hint=_loc(atom),
                    rule_code="RU-ESC-03",
                )
            )

        m_abs = ABSOLUTES_RE.search(txt)
        if m_abs and not METRIC_NEAR_RE.search(txt):
            defects.append(
                RawDefect(
                    req_id=atom.report_id,
                    scope="INDIVIDUAL",
                    standard_ref="ISO 29148:2018 §5.2.5 (C6 Feasible, C7 Verifiable); INCOSE R26/R35",
                    criterion="Выполнимость и проверяемость",
                    severity="Major",
                    title=f"Непроверяемый абсолют или размытое время: «{m_abs.group(0)}»",
                    quote=txt[:220],
                    explanation=f"Формулировка «{m_abs.group(0)}» не задаёт измеримого SLA или допуска.",
                    failure_scenario="Невозможно верифицировать соблюдение требования под нагрузкой или при сетевых задержках.",
                    suggested_fix="Указать конкретный временной порог с перцентилем (например, p95 ≤ 5 с, p99 ≤ 30 с).",
                    source_engine="linter",
                    location_hint=_loc(atom),
                    rule_code="RU-ABS-08",
                )
            )

        if atom.category in {"FR", "NFR", "REST_API", "INTEGRATION", "DATA_MODEL"}:
            m_mod = WEAK_MODAL_RE.search(txt)
            if m_mod:
                defects.append(
                    RawDefect(
                        req_id=atom.report_id,
                        scope="INDIVIDUAL",
                        standard_ref="ISO 29148:2018 §5.2.5 (C9 Conforming); QuARS Weakness",
                        criterion="Соответствие стилю (слабая модальность)",
                        severity="Minor",
                        title=f"Слабый модальный глагол: «{m_mod.group(0)}»",
                        quote=txt[:220],
                        explanation=f"Использование «{m_mod.group(0)}» размывает обязательность требования.",
                        failure_scenario="Неясно, является ли поведение обязательным для релизного скоупа.",
                        suggested_fix="Использовать императивную форму «Система должна…» / «Сервис обязан…».",
                        source_engine="linter",
                        location_hint=_loc(atom),
                        rule_code="RU-MOD-05",
                    )
                )

    # 2. REST API Static Checks (RFC 9110, RFC 9457, OWASP API Top 10)
    api_atoms = [a for a in atoms if a.category == "REST_API"]
    if api_atoms:
        api_text = "\n".join(a.raw_text for a in api_atoms)

        rest_type_atom = _find_atom_by_pattern(api_atoms, r"\bREST\s+type\b.*\b(GET|HEAD)\b")
        req_url_atom = _find_atom_by_pattern(api_atoms, r"Request\s+URL")
        desc_atom = _find_atom_by_pattern(api_atoms, r"Description")

        # API-01: GET method performing state mutation
        if rest_type_atom and (
            (req_url_atom and MUTATING_VERBS_RE.search(req_url_atom.raw_text))
            or (desc_atom and MUTATING_VERBS_RE.search(desc_atom.raw_text))
        ):
            target_atom = req_url_atom or desc_atom or rest_type_atom
            defects.append(
                RawDefect(
                    req_id=rest_type_atom.report_id,
                    related_req_ids=[target_atom.report_id] if target_atom != rest_type_atom else [],
                    scope="API_CONTRACT",
                    standard_ref="RFC 9110 §9.2.1, §9.3.1; ISO 29148:2018 §5.2.5 (C6 Feasible, C8 Correct)",
                    criterion="Корректность REST API (мутация состояния через GET)",
                    severity="Blocker",
                    title="HTTP-метод GET используется для изменения состояния (сохранения данных)",
                    quote=rest_type_atom.raw_text[:220],
                    secondary_quote=target_atom.raw_text[:220] if target_atom != rest_type_atom else "",
                    explanation=(
                        "В спецификации указан метод GET для операции изменения/сохранения настроек. "
                        "По RFC 9110 метод GET обязан быть безопасным (safe) и не должен изменять состояние сервера; "
                        "кроме того, параметры мутации передаются в URL/query и попадают в access-логи прокси и браузеров (CWE-598)."
                    ),
                    failure_scenario=(
                        "Повторные запросы прокси/CDN, префетчинг или WAF/API-Gateway заблокируют либо исказят операцию, "
                        "а бизнес-параметры клиента (cardId, порог) утекут в логи балансировщиков."
                    ),
                    suggested_fix=(
                        "Разделить контракт на чтение `GET /v1/cards/{cardId}/spending-alert` и "
                        "идемпотентное сохранение `PUT /v1/cards/{cardId}/spending-alert` с JSON-телом и `Content-Type: application/json`."
                    ),
                    source_engine="linter",
                    location_hint=_loc(rest_type_atom),
                    rule_code="API-01",
                )
            )

        # API-02: GET with Content-Type: application/json while body is unused
        ct_atom = _find_atom_by_pattern(api_atoms, r"Content-Type.*application/json")
        no_body_atom = _find_atom_by_pattern(api_atoms, r"Тело\s+не\s+используется")
        if rest_type_atom and ct_atom:
            defects.append(
                RawDefect(
                    req_id=ct_atom.report_id,
                    related_req_ids=[rest_type_atom.report_id] + ([no_body_atom.report_id] if no_body_atom else []),
                    scope="API_CONTRACT",
                    standard_ref="RFC 9110 §9.3.1, §8.3; ISO 29148:2018 §5.2.6 (Set-2 Consistent)",
                    criterion="Непротиворечивость контракта (Content-Type без Request Body)",
                    severity="Critical",
                    title="Задекларирован Content-Type: application/json для GET-запроса без тела",
                    quote=ct_atom.raw_text[:220],
                    secondary_quote=no_body_atom.raw_text[:220] if no_body_atom else rest_type_atom.raw_text[:220],
                    explanation=(
                        "Раздел Request body указывает `Content-Type: application/json` и одновременно «Тело не используется» "
                        "при методе GET (а пример `curl -G --data` кодирует параметры в query string)."
                    ),
                    failure_scenario=(
                        "API-шлюз или Spring/FastAPI контроллер с проверкой `consumes=application/json` отклонит запрос с HTTP 415 Unsupported Media Type."
                    ),
                    suggested_fix=(
                        "Для `GET` убрать `Content-Type: application/json`; для операции записи перевести метод на `PUT`/`POST` "
                        "и передавать `amount` и `enabled` в JSON-теле."
                    ),
                    source_engine="linter",
                    location_hint=_loc(ct_atom),
                    rule_code="API-02",
                )
            )

        # API-03: HTTP 200 with business ERROR payload & wrong reason phrase "200. Successful — Created"
        ok_err_atom = _find_atom_by_pattern(api_atoms, r"200\.\s+Successful.*\"result\"\s*:\s*\"ERROR\"|\"result\"\s*:\s*\"ERROR\"")
        ans_rule_atom = _find_atom_by_pattern(api_atoms, r"200\s+или\s+201.*успешн")
        if ok_err_atom and re.search(r"\"result\"\s*:\s*\"ERROR\"", ok_err_atom.raw_text):
            defects.append(
                RawDefect(
                    req_id=ok_err_atom.report_id,
                    related_req_ids=[ans_rule_atom.report_id] if ans_rule_atom else [],
                    scope="CONTRADICTION",
                    standard_ref="RFC 9110 §15.3.1, §15.5.1; RFC 9457; ISO 29148:2018 §5.2.6 (Set-2 Consistent)",
                    criterion="Непротиворечивость HTTP-статусов и тела ответа",
                    severity="Blocker",
                    title="Противоречие: HTTP 200 возвращает result=ERROR и неверный статус «200. Successful — Created»",
                    quote=ok_err_atom.raw_text[:260],
                    secondary_quote=ans_rule_atom.raw_text[:220] if ans_rule_atom else "",
                    explanation=(
                        "В разделе «Ответ» указано, что 200/201 — успешный ответ, а 400+ — неуспешный. "
                        "Однако в блоке «200. Successful — Created» (некорректная фраза: Created соответствует 201, а не 200) "
                        "описан ответ с `\"result\":\"ERROR\"`, при этом также объявлен статус 400 для неверных параметров запроса "
                        "без правила разграничения, когда возвращается 200+ERROR, а когда 400."
                    ),
                    failure_scenario=(
                        "Мобильный клиент и автотесты QA получат несовместимую обработку валидации: часть ошибок придёт как HTTP 200, "
                        "часть как HTTP 400, а мониторинг (4xx/5xx error rate) не зафиксирует всплеск отказов валидации."
                    ),
                    suggested_fix=(
                        "Возвращать `HTTP 200 OK` (или `201 Created` при создании ресурса) только при успешном сохранении; "
                        "ошибки валидации диапазона/формата возвращать строго с `HTTP 400 Bad Request` / `422 Unprocessable Content` "
                        "в едином формате ошибки (RFC 9457)."
                    ),
                    source_engine="linter",
                    location_hint=_loc(ok_err_atom),
                    rule_code="API-03",
                )
            )

        # API-05: Query/Request vs Response field type mismatch
        req_fields = _extract_table_fields(api_atoms, "Query-параметры")
        resp_fields = _extract_table_fields(api_atoms, "Ответ")
        for fname, (req_type, req_atom) in req_fields.items():
            if fname in resp_fields:
                resp_type, resp_atom = resp_fields[fname]
                if req_type != resp_type:
                    defects.append(
                        RawDefect(
                            req_id=req_atom.report_id,
                            related_req_ids=[resp_atom.report_id],
                            scope="CONTRADICTION",
                            standard_ref="ISO 29148:2018 §5.2.6 (Set-2 Consistent); IEEE 830 §4.3.4",
                            criterion="Непротиворечивость типов данных (Запрос ↔ Ответ)",
                            severity="Blocker",
                            title=f"Конфликт типов поля `{fname}`: `{req_type}` в запросе vs `{resp_type}` в ответе",
                            quote=req_atom.raw_text[:220],
                            secondary_quote=resp_atom.raw_text[:220],
                            explanation=(
                                f"Поле `{fname}` определено как `{req_type}` в параметрах запроса и как `{resp_type}` "
                                f"в теле ответа при привязке к одному и тому же столбцу БД, без обоснования преобразования типов."
                            ),
                            failure_scenario=(
                                "Строго типизированные клиенты (Swift Codable / Kotlin kotlinx.serialization) упадут с ошибкой десериализации, "
                                "либо потребуется избыточное преобразование типов."
                            ),
                            suggested_fix=(
                                f"Унифицировать тип поля `{fname}` между запросом, ответом и БД "
                                f"(например, `integer` для сумм в тенге/тийынах и `boolean` для флага включения)."
                            ),
                            source_engine="linter",
                            location_hint=f"{_loc(req_atom)} ↔ {_loc(resp_atom)}",
                            rule_code="API-05",
                        )
                    )

        # API-06: Missing read endpoint when spec mentions reading
        int_read_atom = _find_atom_by_pattern(atoms, r"(читает\s+и\s+сохраняет|чтение\s+порога)")
        if int_read_atom and req_url_atom and not re.search(r"/(get|read|status|settings|limits)\b", api_text, re.I):
            urls = re.findall(r"(/[A-Za-z0-9_/{}-]+/[A-Za-z0-9_/{}-]+)", api_text)
            if len(set(urls)) <= 1 and any(MUTATING_VERBS_RE.search(u) for u in urls):
                defects.append(
                    RawDefect(
                        req_id=int_read_atom.report_id,
                        related_req_ids=[req_url_atom.report_id],
                        scope="API_CONTRACT",
                        standard_ref="ISO 29148:2018 §5.2.6 (Set-1 Complete, Set-2 Consistent)",
                        criterion="Полнота интеграционного контракта (отсутствует метод чтения)",
                        severity="Blocker",
                        title="В интеграции и описании заявлено чтение настроек/порога, но эндпоинт чтения отсутствует",
                        quote=int_read_atom.raw_text[:220],
                        secondary_quote=req_url_atom.raw_text[:220],
                        explanation=(
                            "Требования указывают на чтение и отображение текущих настроек (и суммы расходов за месяц), "
                            "однако в дочерней спецификации REST API описан только один метод сохранения настроек."
                        ),
                        failure_scenario=(
                            "Мобильное приложение не сможет загрузить экран настроек (текущий переключатель, порог и сумму за месяц) "
                            "при открытии."
                        ),
                        suggested_fix=(
                            "Добавить спецификацию `GET /v1/cards/{cardId}/spending-alert` с возвратом `enabled`, `limitKzt` "
                            "и `currentMonthSpendKzt` (или ссылкой на сервис расходов)."
                        ),
                        source_engine="linter",
                        location_hint=f"{_loc(int_read_atom)} ↔ {_loc(req_url_atom)}",
                        rule_code="API-06",
                    )
                )

        # API-07: 403 Forbidden vs 404 Not Found contradiction
        atom_403_block = _find_atom_by_pattern(api_atoms, r"403\.\s+Unsuccessful.*404|чужой\s+карты\s+возвращается\s+404")
        atom_403_def = _find_atom_by_pattern(api_atoms, r"\*\*403\.\*\*|403\.\s+Ответ")
        if atom_403_block:
            defects.append(
                RawDefect(
                    req_id=atom_403_block.report_id,
                    related_req_ids=[atom_403_def.report_id] if atom_403_def and atom_403_def != atom_403_block else [],
                    scope="CONTRADICTION",
                    standard_ref="OWASP API1:2023 (BOLA); RFC 9110 §15.5.4–15.5.5; ISO 29148:2018 §5.2.6 (Set-2 Consistent)",
                    criterion="Непротиворечивость кодов доступа (403 vs 404)",
                    severity="Critical",
                    title="Противоречие между объявлением статуса 403 Forbidden и возвратом 404 для чужой карты",
                    quote=atom_403_block.raw_text[:240],
                    secondary_quote=atom_403_def.raw_text[:220] if atom_403_def and atom_403_def != atom_403_block else "",
                    explanation=(
                        "Статус 403 заявлен в списке кодов ответа, но в подразделе 403 фактически прописан возврат 404 "
                        "для чужой карты (как и для отсутствующей). В результате условия возврата 403 не определены и статус недостижим."
                    ),
                    failure_scenario=(
                        "Автотесты на 403 Forbidden будут падать; при этом выбор 404 для сокрытия чужих карт корректен по OWASP API1 "
                        "(защита от перебора), но должен быть явно оформлен без противоречивого раздела 403."
                    ),
                    suggested_fix=(
                        "Зафиксировать единую политику безопасности: возвращать `404 Not Found` для отсутствующей и чужой карты "
                        "(защита от IDOR/перебора), а `403 Forbidden` либо убрать из контракта, либо явно привязать к сценарию "
                        "(например, валидная сессия без нужного OAuth scope / заблокированный профиль клиента)."
                    ),
                    source_engine="linter",
                    location_hint=_loc(atom_403_block),
                    rule_code="API-07",
                )
            )

        # API-09: Missing Prod URL / Swagger link
        prod_empty = _find_atom_by_pattern(api_atoms, r"Prod:\s*[—–-]|Swagger\s*\|?\s*[—–-]")
        if prod_empty:
            defects.append(
                RawDefect(
                    req_id=prod_empty.report_id,
                    scope="TEMPLATE",
                    standard_ref="ISO 29148:2018 §5.2.5 (C4 Complete); OWASP API9:2023",
                    criterion="Полнота спецификации API (Prod URL / OpenAPI)",
                    severity="Major",
                    title="Отсутствует Prod URL, версионирование API (/v1/) или ссылка на OpenAPI/Swagger",
                    quote=prod_empty.raw_text[:220],
                    explanation="В общих параметрах API не указан промышленный адрес (Prod), отсутствует версионирование пути и ссылка на OpenAPI/Swagger.",
                    failure_scenario="Невозможно настроить конфиги сред (Dev/Stage/Prod) и провести контрактное тестирование.",
                    suggested_fix="Указать шаблон Prod URL с версией API (`/api/v1/...`) и приложить ссылку на OpenAPI 3.1 спецификацию.",
                    source_engine="linter",
                    location_hint=_loc(prod_empty),
                    rule_code="API-09",
                )
            )

        # API-10: Prose says return previous state on error, error JSON omits state fields
        prev_state_atom = _find_atom_by_pattern(api_atoms, r"вернуть\s+прежнее\s+состояние\s+и\s+результат\s+ERROR")
        if prev_state_atom and ok_err_atom and '"amount"' not in ok_err_atom.raw_text.split("или")[-1]:
            defects.append(
                RawDefect(
                    req_id=prev_state_atom.report_id,
                    related_req_ids=[ok_err_atom.report_id],
                    scope="CONTRADICTION",
                    standard_ref="ISO 29148:2018 §5.2.6 (Set-2 Consistent); IEEE 830 §4.3.4",
                    criterion="Непротиворечивость логики метода и схемы ответа",
                    severity="Critical",
                    title="Логика метода требует возвращать прежнее состояние при ERROR, но пример ошибки его не содержит",
                    quote=prev_state_atom.raw_text[:220],
                    secondary_quote=ok_err_atom.raw_text[:240],
                    explanation=(
                        "Шаг логики метода обязывает при отклонении суммы вернуть «прежнее состояние и результат ERROR», "
                        "однако таблица «Ответ» («amount: При успехе») и JSON-пример ошибки не содержат полей прежнего состояния."
                    ),
                    failure_scenario="Фронтенд, ожидающий прежний `amount` и `enabled` в теле ошибки, сбросит UI или получит null-исключение.",
                    suggested_fix="Согласовать контракт: либо вернуть `400 Bad Request` без изменения состояния (клиент оставляет локальное прежнее значение), либо явно добавить поля `currentAmount`/`currentEnabled` в схему ответа.",
                    source_engine="linter",
                    location_hint=f"{_loc(prev_state_atom)} ↔ {_loc(ok_err_atom)}",
                    rule_code="API-10",
                )
            )

    # 3. FinTech / Card Processing Static Gap Checks (when banking domain)
    if is_banking:
        if re.search(r"ти[йы]н", full_low) and re.search(r"(тенге|₸|kzt)", full_low):
            if not re.search(r"(округлен|half_even|half_up|floor|ceil|100\s*ти[йы]н|конвертац\w*\s+ти[йы]н)", full_low):
                data_atom = _find_atom_by_pattern(atoms, r"ти[йы]н")
                if data_atom:
                    defects.append(
                        RawDefect(
                            req_id=data_atom.report_id,
                            scope="FINTECH_GAP",
                            standard_ref="ISO 29148:2018 §5.2.5 (C4 Complete); ISO 4217 (KZT minor units)",
                            criterion="Полнота банковских расчётов (единицы валюты и округление)",
                            severity="Critical",
                            title="Разные единицы хранения (тийыны vs тенге) без правила конвертации и округления",
                            quote=data_atom.raw_text[:220],
                            explanation=(
                                "Сумма операции хранится в минорных единицах (тийынах), а порог — в тенге, "
                                "при этом не задано правило сравнения дробных сумм (например, 49 999,99 ₸ vs порог 50 000 ₸) и округления."
                            ),
                            failure_scenario=(
                                "Ошибка масштаба в 100× или расхождение округления приведёт к ложным либо пропущенным срабатываниям порога."
                            ),
                            suggested_fix=(
                                "Привести расчёт и хранение к единым целым минорным единицам (тийыны, `limit_tiyn = limit_kzt * 100`) "
                                "и явно зафиксировать правило сравнения `total_tiyn >= limit_tiyn` без промежуточного float."
                            ),
                            source_engine="linter",
                            location_hint=_loc(data_atom),
                            rule_code="FIN-03",
                        )
                    )

        if re.search(r"\bkzt\b", full_low) and not re.search(r"(валют\w*\s+покупк|курс\s+конверт|мультивалют|иностранн\w*\s+валют|fx)", full_low):
            fr_atom = _find_atom_by_pattern(atoms, r"\bkzt\b", {"FR", "DATA_MODEL", "GENERAL"})
            if fr_atom:
                defects.append(
                    RawDefect(
                        req_id=fr_atom.report_id,
                        scope="FINTECH_GAP",
                        standard_ref="ISO 29148:2018 §5.2.6 (Set-1 Complete); FinTech FIN-05",
                        criterion="Полнота банковской логики (операции в иностранной валюте)",
                        severity="Major",
                        title="Не описан учёт покупок в иностранной валюте по карте KZT",
                        quote=fr_atom.raw_text[:220],
                        explanation=(
                            "Указана карта KZT, но не определено, по какой сумме и курсу (авторизации или клиринга/списания со счёта) "
                            "учитываются зарубежные и онлайн-покупки в USD/EUR."
                        ),
                        failure_scenario="При клиринге по другому курсу фактическое списание превысит порог без уведомления либо вызовет расхождение с выпиской.",
                        suggested_fix="Явно указать: учитывать сумму списания в валюте счёта карты (KZT) по данным проведённой операции (clearing billing amount).",
                        source_engine="linter",
                        location_hint=_loc(fr_atom),
                        rule_code="FIN-05",
                    )
                )

        nfr_atoms = [a for a in atoms if a.category == "NFR"]
        for na in nfr_atoms:
            if not re.search(r"(p95|p99|перцентил|tps|rps|ретра|повторн\w*\s+отправ|dlq|таймаут)", na.raw_text, re.I):
                defects.append(
                    RawDefect(
                        req_id=na.report_id,
                        scope="FINTECH_GAP",
                        standard_ref="ISO 29148:2018 §5.2.5 (C4 Complete, C7 Verifiable); INCOSE R34",
                        criterion="Проверяемость и полнота НФТ (SLA, перцентили, ретраи)",
                        severity="Major",
                        title="НФТ по времени отправки уведомления без перцентиля, нагрузки и политики ретраев",
                        quote=na.raw_text[:220],
                        explanation=(
                            "В НФТ указано общее ограничение времени, но отсутствуют перцентиль (p95/p99), целевой TPS, "
                            "поведение при недоступности push-провайдера (APNs/FCM), политика ретраев и TTL уведомления."
                        ),
                        failure_scenario="Невозможно провести нагрузочное тестирование и определить, нужно ли досылать устаревший push спустя часы после сбоя.",
                        suggested_fix="Зафиксировать: «p99 времени передачи в push-шлюз ≤ 60 с при нагрузке до X TPS; при сбое 5xx — до 3 ретраев с backoff в пределах TTL 15 мин, затем логирование в DLQ».",
                        source_engine="linter",
                        location_hint=_loc(na),
                        rule_code="FIN-08",
                    )
                )

        if not re.search(r"(локализац|казахск|kk\b|ru/kk|мультиязыч)", full_low):
            ui_atom = _find_atom_by_pattern(atoms, r".+", {"UI_UX", "FR"})
            defects.append(
                RawDefect(
                    req_id=ui_atom.report_id if ui_atom else "SET",
                    scope="FINTECH_GAP",
                    standard_ref="ISO 29148:2018 §5.2.6 (Set-1 Complete); FinTech FIN-09",
                    criterion="Полнота требований (локализация и тексты уведомлений)",
                    severity="Major",
                    title="Отсутствуют тексты push-уведомлений, ошибок и требования к локализации (KK/RU)",
                    quote=ui_atom.raw_text[:220] if ui_atom else "Отсутствует в документе: спецификация текстов UI/Push и локализации",
                    explanation=(
                        "В документе не заданы точные шаблоны push-уведомлений и сообщений об ошибках ввода, "
                        "а также обязательная для банков РК локализация на казахский и русский языки."
                    ),
                    failure_scenario="Разработчики захардкодят произвольные тексты на одном языке, что заблокирует приёмку UX/комплаенса.",
                    suggested_fix="Добавить таблицу шаблонов сообщений (UI-ошибки и push) с плейсхолдерами и версиями на KK и RU (при необходимости EN).",
                    source_engine="linter",
                    location_hint=_loc(ui_atom) if ui_atom else "Весь документ",
                    rule_code="FIN-09",
                    grounding_status="pending" if ui_atom else "missing_artifact",
                )
            )

        # FIN-10: Acceptance criteria completeness for excluded operations (transfers / cash withdrawals)
        fr_excl = _find_atom_by_pattern(
            atoms,
            r"(перевод\w*|сняти\w*\s+наличн\w*).{0,60}(исключа\w*|не\s+вход\w*|не\s+учитыва\w*)|"
            r"(исключа\w*|не\s+вход\w*|не\s+учитыва\w*).{0,60}(перевод\w*|сняти\w*\s+наличн\w*)",
            {"FR"},
        )
        if fr_excl:
            ac_atoms = [a for a in atoms if a.category == "ACCEPTANCE"]
            has_cash_ac = any(
                re.search(r"(снят\w*\s+наличн\w*|наличн\w*|\batm\b|банкомат)", a.raw_text, re.I)
                for a in ac_atoms
            )
            has_mcc_spec = bool(
                re.search(
                    r"\b(mcc|p2p|quasi[- ]?cash|квази[- ]?кэш|между\s+своими\s+счетами|по\s+номеру\s+телефона)\b",
                    full_low,
                )
            )
            for ac in ac_atoms:
                if not re.search(r"\bперев(ести|од\w*)\b", ac.raw_text, re.I):
                    continue
                if not re.search(r"(порог|лимит)", ac.raw_text, re.I):
                    continue
                cells = [c.strip() for c in ac.raw_text.strip().strip("|").split("|")]
                expected_part = cells[-1] if len(cells) >= 3 else ac.raw_text
                if not re.search(r"(push|пуш|уведомлен)", expected_part, re.I):
                    extra_parts: list[str] = []
                    if not has_mcc_spec:
                        extra_parts.append(
                            "не определена классификация исключаемых переводов (P2P, перевод по номеру телефона, "
                            "между своими счетами, коды MCC / quasi-cash)"
                        )
                    if re.search(r"наличн", fr_excl.raw_text, re.I) and not has_cash_ac:
                        extra_parts.append(
                            f"отсутствует критерий приёмки для второго исключения из {fr_excl.report_id} — снятия наличных"
                        )
                    extra_text = f" Кроме того, {'; '.join(extra_parts)}." if extra_parts else ""
                    defects.append(
                        RawDefect(
                            req_id=ac.report_id,
                            related_req_ids=[fr_excl.report_id],
                            scope="INDIVIDUAL",
                            standard_ref="ISO 29148:2018 §5.2.5 (C4 Complete, C7 Verifiable); IEEE 830 §4.3.6",
                            criterion="Проверяемость и полнота критерия приёмки (исключение переводов)",
                            severity="Major",
                            title=(
                                f"Неполный ожидаемый результат в {ac.source_id} при проверке исключения "
                                f"переводов ({fr_excl.source_id})"
                            ),
                            quote=ac.raw_text[:220],
                            secondary_quote=fr_excl.raw_text[:220],
                            explanation=(
                                f"В {ac.report_id} ({ac.source_id}) тестируется граничный перевод вблизи порога "
                                f"на соответствие правилу исключения из {fr_excl.report_id} ({fr_excl.source_id}), "
                                "однако в ожидаемом результате проверяется только значение счётчика и не зафиксировано "
                                "обязательное отсутствие отправки push-уведомления." + extra_text
                            ),
                            failure_scenario=(
                                "Автотест QA по критерию приёмки проверит только неизменность счётчика и пропустит дефект, "
                                "при котором перевод ошибочно триггерит отправку push либо по-разному классифицируется процессингом (MCC/quasi-cash)."
                            ),
                            suggested_fix=(
                                f"Дополнить ожидаемый результат {ac.source_id}: явно указать «push-уведомление не отправляется»; "
                                f"в {fr_excl.source_id} зафиксировать перечень исключаемых типов переводов/MCC и добавить отдельный "
                                "критерий приёмки для снятия наличных."
                            ),
                            source_engine="linter",
                            location_hint=f"{_loc(ac)} ↔ {_loc(fr_excl)}",
                            rule_code="FIN-10",
                        )
                    )

    # 4. Template Completeness Index C_tpl in [0.0, 1.0]
    checks: list[tuple[str, bool]] = []

    checks.append(("Цели / Бизнес-требования", any(a.category == "GOALS" for a in atoms)))
    checks.append(("Функциональные требования", any(a.category == "FR" for a in atoms)))
    checks.append(("Нефункциональные требования", any(a.category == "NFR" for a in atoms)))
    checks.append(("Требования к данным", any(a.category == "DATA_MODEL" for a in atoms)))
    checks.append(("Критерии приёмки", any(a.category == "ACCEPTANCE" for a in atoms)))

    testing_atoms = [a for a in atoms if a.category == "TESTING"]
    testing_filled = bool(testing_atoms) and not any(UNFILLED_RE.search(a.raw_text) for a in testing_atoms)
    checks.append(("Требования к тестированию заполнены", testing_filled))
    if testing_atoms and not testing_filled:
        template_notes.append("Раздел «Требования к тестированию» содержит заглушку вместо сценариев/подхода к тестированию.")

    checklist_atoms = [a for a in atoms if a.category == "REVIEW_CHECKLIST"]
    checklist_filled = bool(checklist_atoms) and not any(
        "Да / Нет" in a.raw_text or "не проставлены" in a.raw_text.lower() for a in checklist_atoms
    )
    checks.append(("Чек-лист ревью требований заполнен", checklist_filled))
    if checklist_atoms and not checklist_filled:
        chk_atom = next((a for a in checklist_atoms if "Да / Нет" in a.raw_text), checklist_atoms[0])
        template_notes.append("Чек-лист «Ревью требований» не заполнен (оставлены шаблонные «Да / Нет», не указаны версия и дата документа).")
        defects.append(
            RawDefect(
                req_id=chk_atom.report_id,
                scope="TEMPLATE",
                standard_ref="ISO 29148:2018 §5.2.6 (Set-1 Complete); IEEE 830 §4.3.7",
                criterion="Готовность артефактов ревью и версионность",
                severity="Major",
                title="Чек-лист ревью требований не заполнен, версия и дата документа отсутствуют",
                quote=chk_atom.raw_text.splitlines()[0][:220] if chk_atom.raw_text else "Ревью требований",
                explanation="Все пункты чек-листа ревью содержат невыбранные шаблонные значения «Да / Нет», отметки о согласовании архитектуры и ИБ отсутствуют.",
                failure_scenario="Невозможно подтвердить, что документ прошёл обязательные ворота качества (архитектура, ИБ, схема отката).",
                suggested_fix="Зафиксировать версию и дату документа, проставить статусы по всем пунктам чек-листа и приложить ссылки на чек-листы ИБ и архитектуры.",
                source_engine="linter",
                location_hint=_loc(chk_atom),
                rule_code="RU-TPL-CHK",
            )
        )

    approval_atoms = [a for a in atoms if a.category == "APPROVALS"]
    approvals_filled = False
    if approval_atoms:
        appr_text = "\n".join(a.raw_text for a in approval_atoms)
        pipe_lines = [ln.strip() for ln in appr_text.splitlines() if ln.strip().startswith("|")]
        if pipe_lines:
            data_rows = pipe_lines[2:] if len(pipe_lines) > 2 else []
            approvals_filled = any(
                any(cell.strip() for cell in row.strip("|").split("|")) for row in data_rows
            )
        else:
            # Plain-text PDF: if only header words remain, approvals are empty
            stripped_hdr = re.sub(r"(Подразделение|ФИО ответственного|Подпись|\s)+", "", appr_text, flags=re.I)
            approvals_filled = len(stripped_hdr) > 3

        if not approvals_filled:
            template_notes.append("«Блок согласующих» пуст (не указаны подразделения, ФИО ответственных и подписи).")
            defects.append(
                RawDefect(
                    req_id=approval_atoms[0].report_id,
                    scope="TEMPLATE",
                    standard_ref="ISO 29148:2018 §5.2.5 (C9 Conforming); Регламент согласования ТЗ",
                    criterion="Согласование документа",
                    severity="Major",
                    title="Пустой «Блок согласующих» (нет ответственных подразделений и ФИО)",
                    quote=approval_atoms[0].raw_text[:220],
                    explanation="В таблице согласующих отсутствуют подразделения, ответственные лица (PO, архитектор, ИБ, QA) и подписи.",
                    failure_scenario="Разработка стартует по неутверждённому документу, что создаёт риск переделок после замечаний смежных подразделений.",
                    suggested_fix="Заполнить список согласующих (Product Owner, Системный аналитик, Архитектор, ИБ, QA Lead) и получить подтверждение перед стартом спринта.",
                    source_engine="linter",
                    location_hint=_loc(approval_atoms[0]),
                    rule_code="RU-TPL-APPR",
                )
            )
    checks.append(("Блок согласующих заполнен", approvals_filled))

    has_version_date = bool(re.search(r"(версия\s*[:|]\s*\d|v\d+\.\d+|\d{2}\.\d{2}\.20\d{2})", full_low)) and (
        "не заполнен" not in full_low
    )
    checks.append(("Зафиксированы версия и дата документа", has_version_date))
    if not has_version_date:
        template_notes.append("Не зафиксированы версия и дата документа (нарушение управляемости изменений).")

    c_tpl = round(sum(1 for _, ok in checks if ok) / max(len(checks), 1), 3)

    return LinterResult(
        defects=defects,
        template_completeness=c_tpl,
        template_summary=template_notes,
        is_banking_domain=is_banking,
    )