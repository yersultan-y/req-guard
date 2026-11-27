#!/usr/bin/env python3
"""ReqGuard CLI — Однокомандный агент статической проверки требований (BCC-HUB x MNU).

Примеры запуска:
  python cli.py review docs/requirements.md output/report.md
  python cli.py review docs/requirements.pdf output/report.md --json output/report.json
  python cli.py review docs/requirements.md output/report.md --offline
  python cli.py check-env
"""

from __future__ import annotations

import os
import warnings
warnings.filterwarnings("ignore")
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv(ROOT / ".env")
except ImportError:
    env_file = ROOT / ".env"
    if env_file.exists():
        for raw_ln in env_file.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from req_guard import get_agent_version
from req_guard.auditor import run_audit
from req_guard.reporter import write_report_files

app = typer.Typer(
    name="req-guard",
    help="ИИ-агент статической проверки требований (ISO/IEC/IEEE 29148:2018 & IEEE 830-1998).",
    add_completion=False,
)
console = Console(stderr=True)


@app.command("review")
def review(
    input_file: Path = typer.Argument(..., help="Путь к файлу требований (.pdf, .md, .docx, .txt)"),
    output_file: Path = typer.Argument(..., help="Путь к выходному файлу отчёта (.md)"),
    json_out: Optional[Path] = typer.Option(
        None, "--json", help="Опциональный путь для сохранения структурированного JSON-отчёта"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Явно задать модель LLM (например gemini-4-hydrogen или gemini-3.8-flash)"
    ),
    provider: str = typer.Option(
        "gemini", "--provider", "-p", help="Провайдер LLM: gemini | openai_compatible"
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Игнорировать локальный SHA-256 кэш и выполнить свежие вызовы LLM"
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Запуск только детерминированного линтера (0 токенов, без API-ключа)"
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Возвращать CI/CD exit code (0=GO, 1=CONDITIONAL GO, 2=NO-GO); по умолчанию 0 при успешной записи отчёта",
    ),
) -> None:
    """Проверить документ требований и сформировать отчёт на русском языке."""
    console.print(
        Panel.fit(
            f"[bold cyan]ReqGuard[/bold cyan] {get_agent_version()}  |  "
            f"Вход: [bold]{input_file}[/bold]  →  Отчёт: [bold]{output_file}[/bold]",
            border_style="cyan",
        )
    )

    try:
        report = run_audit(
            input_path=input_file,
            provider=provider,
            preferred_model=model,
            use_cache=not no_cache,
            offline=offline,
            progress_cb=lambda msg: console.print(f"[dim]•[/dim] {msg}"),
        )
        saved_path = write_report_files(report, output_file, json_out)
    except Exception as exc:
        console.print(f"[bold red]Ошибка выполнения:[/bold red] {exc}")
        raise typer.Exit(code=1)

    sc = report.score
    verdict_color = "green" if sc.verdict == "GO" else ("yellow" if sc.verdict == "CONDITIONAL GO" else "red")

    tbl = Table(title="Итоги статического аудита", show_header=True, header_style="bold")
    tbl.add_column("Метрика")
    tbl.add_column("Значение", justify="right")
    tbl.add_row("Вердикт", f"[bold {verdict_color}]{sc.verdict}[/bold {verdict_color}] (CI exit={sc.exit_code})")
    tbl.add_row("Readiness Score", f"[bold]{sc.score} / 100[/bold]")
    tbl.add_row("Нарезано элементов / требований", f"{len(report.requirements)} / {sc.n_requirements}")
    tbl.add_row(
        "Дефекты (B / C / M / m)",
        f"{sc.counts_by_severity['Blocker']} / {sc.counts_by_severity['Critical']} / "
        f"{sc.counts_by_severity['Major']} / {sc.counts_by_severity['Minor']}",
    )
    tbl.add_row("Уточняющие вопросы", str(len(report.clarifying_questions)))
    tbl.add_row("Quote Grounding", f"{report.telemetry.quote_grounding_rate}%")
    tbl.add_row("Модели LLM", ", ".join(report.telemetry.models_used))
    tbl.add_row("Время / Токены", f"{report.telemetry.elapsed_seconds}с / {report.telemetry.input_tokens}+{report.telemetry.output_tokens}")
    console.print(tbl)
    console.print(f"[bold green]Отчёт сохранён:[/bold green] {saved_path}")
    if json_out:
        console.print(f"[bold green]JSON сохранён:[/bold green] {json_out}")

    if strict:
        raise typer.Exit(code=sc.exit_code)


@app.command("check-env")
def check_env() -> None:
    """Проверить окружение: наличие GEMINI_API_KEY и установленные парсеры."""
    import importlib

    tbl = Table(title="Диагностика окружения ReqGuard")
    tbl.add_column("Компонент")
    tbl.add_column("Статус")

    has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    tbl.add_row("GEMINI_API_KEY (.env / env)", "[green]OK[/green]" if has_key else "[red]НЕ ЗАДАН[/red]")

    for mod, label in [
        ("google.genai", "google-genai SDK"),
        ("pymupdf4llm", "pymupdf4llm (PDF основной)"),
        ("pdfplumber", "pdfplumber (PDF fallback)"),
        ("pypdf", "pypdf (PDF базовый)"),
        ("docx", "python-docx (DOCX)"),
        ("rapidfuzz", "rapidfuzz (Quote Grounding)"),
        ("pydantic", "pydantic v2"),
        ("jinja2", "jinja2"),
    ]:
        try:
            importlib.import_module(mod)
            tbl.add_row(label, "[green]OK[/green]")
        except ImportError:
            tbl.add_row(label, "[yellow]Не установлен[/yellow]")

    console.print(tbl)


if __name__ == "__main__":
    app()
