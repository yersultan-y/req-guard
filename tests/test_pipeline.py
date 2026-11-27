"""Unit & integration tests for ReqGuard deterministic layers, grounding, scoring, and parsers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from req_guard.auditor import run_audit
from req_guard.grounder import verify_and_ground_defects
from req_guard.parser import parse_document
from req_guard.reporter import render_markdown_report
from req_guard.rules_engine import run_deterministic_linter
from req_guard.schemas import RawDefect
from req_guard.scoring import compute_readiness_score
from req_guard.slicer import slice_document

MINI_SPEC = """# Тестовая спецификация

## Часть A. Новый функционал

### Функциональные требования
- **Ф-1.** Система должна работать быстро и корректно при необходимости.
- **Ф-2.** Держатель активной карты KZT задаёт порог от 1 000 до 1 000 000 ₸.

### Требования к данным
Хранить сумму покупки в тиынах и порог в тенге.

### Требования к тестированию
заполняются тестировщиками

## Часть B. REST API

### Общие параметры
| Поле | Значение |
| :--- | :--- |
| **Description** | Сохранение порога. Функциональные требования: чтение порога |
| **REST type** | GET |
| **Request URL** | Dev: `/alerts/saveLimit` . Prod: — |

### Параметры запроса
#### Query-параметры
| Parameter | Format | Size | Mandatory | Logic |
| :--- | :--- | :--- | :--- | :--- |
| `amount` | integer | 32 bit | Да | 1 000–1 000 000 |

#### Request body
- **Content-Type:** `application/json` .
- Тело не используется.

### Ответ
Если результат 200 или 201 — успешный. Если результат 400, 401 и далее — неуспешный.

| Parameter | Format | Logic |
| :--- | :--- | :--- |
| `amount` | string | При успехе |

### Статусы
#### 200. Successful — Created
```json
{"result":"ERROR","message":"Проверьте сумму"}
```
"""


class TestReqGuardPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.spec_path = Path(self.tmpdir.name) / "mini.md"
        self.spec_path.write_text(MINI_SPEC, encoding="utf-8")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_parse_slice_and_linter_catches_core_defects(self) -> None:
        doc = parse_document(self.spec_path)
        atoms = slice_document(doc)
        self.assertGreaterEqual(len(atoms), 10)
        self.assertTrue(any(a.source_id == "Ф-1" for a in atoms))
        self.assertTrue(any(a.source_id == "Ф-2" for a in atoms))

        linter = run_deterministic_linter(doc, atoms)
        rules = {d.rule_code for d in linter.defects}
        self.assertIn("API-01", rules)
        self.assertIn("API-02", rules)
        self.assertIn("API-03", rules)
        self.assertIn("API-05", rules)
        self.assertIn("API-06", rules)
        self.assertIn("FIN-03", rules)
        self.assertIn("RU-TPL-09", rules)
        self.assertIn("RU-OPN-04", rules)

    def test_quote_grounding_drops_hallucinations(self) -> None:
        doc = parse_document(self.spec_path)
        atoms = slice_document(doc)
        real_def = RawDefect(
            req_id=atoms[0].report_id,
            standard_ref="ISO 29148 §5.2.5",
            criterion="Недвусмысленность",
            severity="Major",
            title="Real",
            quote="Система должна работать быстро и корректно при необходимости",
            explanation="Test",
            suggested_fix="Fix",
        )
        fake_def = RawDefect(
            req_id="REQ-FR-999",
            standard_ref="ISO 29148 §5.2.5",
            criterion="Недвусмысленность",
            severity="Blocker",
            title="Hallucinated",
            quote="Абсолютно выдуманная фраза про квантовый блокчейн которой нет в файле",
            explanation="Fake",
            suggested_fix="Fake",
        )
        verified, dropped, rate = verify_and_ground_defects(doc, atoms, [real_def, fake_def])
        self.assertEqual(len(verified), 1)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(rate, 100.0)

    def test_scoring_blocker_cap_and_verdicts(self) -> None:
        doc = parse_document(self.spec_path)
        atoms = slice_document(doc)
        one_blocker = [
            RawDefect(
                req_id=atoms[0].report_id,
                standard_ref="RFC 9110",
                criterion="API",
                severity="Blocker",
                title="GET mutation",
                quote="GET",
                explanation="Bad",
                suggested_fix="PUT",
            )
        ]
        sc = compute_readiness_score(atoms, one_blocker, template_completeness=1.0)
        self.assertLessEqual(sc.score, 59.0)
        self.assertTrue(sc.blocker_cap_applied)
        self.assertEqual(sc.verdict, "NO-GO")
        self.assertEqual(sc.exit_code, 2)

        sc_clean = compute_readiness_score(atoms, [], template_completeness=1.0)
        self.assertEqual(sc_clean.verdict, "GO")
        self.assertEqual(sc_clean.exit_code, 0)

    def test_offline_end_to_end_report_rendering(self) -> None:
        report = run_audit(self.spec_path, offline=True)
        md = render_markdown_report(report)
        self.assertIn("1. Паспорт прогона", md)
        self.assertIn("3. Как агент нарезал требования", md)
        self.assertIn("6. Реестр уточняющих вопросов команде", md)
        self.assertIn("7. Итог: можно ли начинать разработку и тестирование", md)
        self.assertEqual(report.score.verdict, "NO-GO")


if __name__ == "__main__":
    unittest.main()
