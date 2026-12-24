# ReqGuard — Deterministic & Hybrid Requirements Auditor

> **BCC-HUB × MNU FinTech Hackathon** · Automated static & hybrid auditing of software/banking requirements specifications against **ISO/IEC/IEEE 29148:2018 (§5.2.5, §5.2.6)**, **IEEE Std 830-1998 (§4.3)**, **INCOSE GtWR**, **RFC 9110 / RFC 9457**, and **OWASP API Top 10:2023**.

## Overview (English)

**ReqGuard** audits `.pdf`, `.docx`, `.md`, and `.txt` requirements specifications on CPU-only hardware before engineering or QA begins. It combines a zero-token deterministic linter with a 4-pass structured LLM verification pipeline and programmatic quote grounding (`Exact → rapidfuzz ≥ 88% → Hard Drop`) to eliminate hallucinated findings and output a deterministic `Readiness Score (0–100)` with a CI/CD `GO / CONDITIONAL GO / NO-GO` quality gate.

- **7-Stage Pipeline:** Multi-format parsing (with PDF diagram Vision) → Hierarchical Document AST slicing → Zero-token deterministic rules engine → Canonical Fact Ledger → Per-requirement ISO audit → Cross-requirement contradiction matrix → Adversarial critic, quote grounder, and scoring.
- **Offline & CI/CD Ready:** Run `--offline` for zero-token deterministic checks or `--strict` for CI/CD exit codes (`0 = GO`, `1 = CONDITIONAL GO`, `2 = NO-GO`). Supports on-prem OpenAI-compatible endpoints via `--provider openai_compatible`.

### Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY (or use --offline for zero-token mode)

python cli.py check-env
python cli.py review path/to/requirements.md output/report.md --strict
```

---

## Документация (Русский)

> Автоматический аудит документов с требованиями до начала разработки и тестирования по стандартам **ISO/IEC/IEEE 29148:2018 (п. 5.2.5, 5.2.6)**, **IEEE Std 830-1998 (п. 4.3)**, **INCOSE GtWR**, **RFC 9110 / RFC 9457** и **OWASP API Top 10:2023**.

### Быстрый старт (запуск одной командой)

#### 1. Установка зависимостей (Python 3.10+, CPU, без GPU)
```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows PowerShell

pip install -r requirements.txt
```

#### 2. Получение бесплатного ключа Gemini API и настройка `.env`
1. Откройте [Google AI Studio (aistudio.google.com/apikey)](https://aistudio.google.com/apikey) и нажмите **Create API key** (достаточно бесплатного тарифа Free Tier).
2. Создайте файл `.env` из шаблона и вставьте ключ:
```bash
cp .env.example .env
# Впишите GEMINI_API_KEY=... в файл .env
```
3. Проверьте окружение:
```bash
python cli.py check-env
```

#### 3. Запуск проверки одной командой
Агент принимает **путь к файлу требований** (`.pdf`, `.md`, `.docx`, `.txt`) и **путь к итоговому файлу отчёта** (`.md`):

```bash
python cli.py review path/to/requirements.md output/report.md
```

Дополнительные опции:
```bash
# Проверка PDF-версии документа с дополнительным сохранением JSON-отчёта
python cli.py review path/to/requirements.pdf output/report_pdf.md --json output/report_pdf.json

# Свежий прогон без локального SHA-256 кэша
python cli.py review path/to/requirements.md output/report.md --no-cache

# Явный выбор модели LLM
python cli.py review path/to/requirements.md output/report.md --model gemini-3.8-flash

# Режим CI/CD Quality Gate (exit code: 0 = GO, 1 = CONDITIONAL GO, 2 = NO-GO)
python cli.py review path/to/requirements.md output/report.md --strict

# Быстрый офлайн-прогон только детерминированного линтера (0 токенов, без API-ключа)
python cli.py review path/to/requirements.md output/report_offline.md --offline
```

Итоговый отчёт на русском языке сохраняется по пути, указанному вторым аргументом (например, `output/report.md`).

### Архитектура (7-стадийный гибридный конвейер)

1. **Парсинг (`src/req_guard/parser.py`)** — `.md`, `.pdf`, `.docx`, `.txt` без GPU. PDF: `pymupdf4llm` (`header=False, footer=False`, склейка межстраничных таблиц) → постраничный fallback `pdfplumber` → `pypdf` + PNG-рендер страниц со схемами для Gemini Vision. DOCX: обход XML в точном порядке параграфов и таблиц.
2. **Иерархическая нарезка (`src/req_guard/slicer.py`)** — Document AST, стабильные ID (`REQ-FR-001`, `REQ-AC-001`, `REQ-API-001`…), сохранение исходных ID (`Ф-1`…), построчная нарезка таблиц и склейка блоков HTTP-статусов с JSON-примерами.
3. **Детерминированный линтер — 0 токенов (`src/req_guard/rules_engine.py`)** — Ru-QuARS / INCOSE GtWR, статический аудит REST API (RFC 9110 / RFC 9457 / OWASP API Top 10), банковские FinTech-пробелы и индекс заполненности шаблона $C_{tpl}$.
4. **LLM Проход 1 — Fact Ledger** — канонический JSON-реестр числовых лимитов, полей данных на всех слоях (`UI / API / DB`), HTTP-контрактов и правил переходов (+ Vision на схемах).
5. **LLM Проход 2 — Проверка каждого требования (ISO 29148:2018 п. 5.2.5)** — батчевый аудит атомарных требований с готовыми ISO-переформулировками.
6. **LLM Проход 3 — Кросс-аудит противоречий и набора целиком (ISO 29148:2018 п. 5.2.6 и IEEE 830 п. 4.3)** — направленная сегментация конфликтов (`Цели ↔ ФТ`, `ФТ ↔ ФТ`, `ФТ ↔ AC`, `Данные ↔ ФТ/API`, `Часть A ↔ Часть B REST API`, FinTech edge cases).
7. **LLM Проход 4 — Adversarial Critic + Реестр уточняющих вопросов + 100% Quote Grounding + Скоринг**:
   - **Critic** объединяет дубликаты, отсекает ложные срабатывания (FP) по принципу бремени доказательства (`failure_scenario`) и генерирует **Реестр уточняющих вопросов по ролям** (`Product Owner`, `Системный аналитик`, `Backend / Процессинг`, `Информационная безопасность`, `QA`);
   - **Quote Grounder (`src/req_guard/grounder.py`)** программно сверяет каждую цитату по исходному тексту (`Exact → rapidfuzz ≥ 88% → Hard Drop`);
   - **Scoring (`src/req_guard/scoring.py`)** вычисляет детерминированный `Readiness Score (0–100)` с потолком `≤ 59.0` при наличии хотя бы одного `Blocker` и выдаёт вердикт `GO / CONDITIONAL GO / NO-GO`.

### Выбор модели LLM и отказоустойчивость на Free Tier

- Официальный SDK **`google-genai`** со строгим Structured Outputs (Pydantic v2).
- Каскад моделей по умолчанию: `gemini-4-hydrogen → gemini-3.8-flash → gemini-3.6-flash → gemini-3.5-flash-lite → gemini-2.5-flash`.
- Автоматический exponential backoff при `HTTP 429 / 503` и мгновенный `[FALLBACK]` при `quota_exceeded` / `404`.
- Весь аудит укладывается в **4–5 запросов** с единым неизменяемым префиксом (Implicit Context Caching) и локальным SHA-256 кэшем `.cache/`.
- Поддержка on-prem контура банка через `--provider openai_compatible`.

### Запуск автотестов

```bash
python -m unittest discover -s tests -v
# или
pytest -v
```
