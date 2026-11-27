"""Document ingestion & parsing for Markdown, PDF, DOCX, and TXT without GPU dependencies.

PDF stack:
  1) pymupdf4llm (primary, header=False, footer=False, table_strategy="lines_strict")
  2) pdfplumber (targeted per-page fallback for malformed tables / encoding glitches)
  3) pypdf (lightweight fallback if optional PDF libs are unavailable)
  + PyMuPDF rasterization of diagram/scan pages (BPMN, Sequence, UI) for Gemini Vision.
"""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

from .schemas import PageImage, ParsedDocument


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = re.sub(r"([А-Яа-яЁёA-Za-z])-\n([а-яёa-z])", r"\1\2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_broken_markdown_table(page_md: str) -> bool:
    """Detect malformed pipe tables or corrupted Cyrillic glyphs on a parsed PDF page."""
    if not page_md:
        return False
    bad_chars = page_md.count("\ufffd")
    if len(page_md) > 40 and (bad_chars / len(page_md)) > 0.03:
        return True

    lines = [ln.strip() for ln in page_md.splitlines()]
    in_table = False
    expected_pipes = 0
    mismatch_count = 0
    for ln in lines:
        if ln.startswith("|") and ln.endswith("|"):
            pipes = ln.count("|")
            if not in_table:
                in_table = True
                expected_pipes = pipes
            elif pipes != expected_pipes:
                mismatch_count += 1
        else:
            in_table = False
            expected_pipes = 0
    return mismatch_count >= 2


def _stitch_cross_page_tables(pages_md: list[str]) -> str:
    """Merge Markdown tables split across PDF page boundaries and strip repeated headers."""
    if not pages_md:
        return ""
    merged_pages: list[str] = [pages_md[0].rstrip()]

    for nxt in pages_md[1:]:
        prev_lines = merged_pages[-1].splitlines()
        nxt_lines = nxt.lstrip().splitlines()
        if not prev_lines or not nxt_lines:
            merged_pages.append(nxt.strip())
            continue

        prev_last = prev_lines[-1].strip()
        nxt_first = nxt_lines[0].strip()
        is_prev_table = prev_last.startswith("|") and prev_last.endswith("|")
        is_nxt_table = nxt_first.startswith("|") and nxt_first.endswith("|")

        if is_prev_table and is_nxt_table and prev_last.count("|") == nxt_first.count("|"):
            drop_n = 0
            if len(nxt_lines) >= 2 and re.match(r"^\|\s*:?-{2,}", nxt_lines[1].strip()):
                drop_n = 2
            merged_pages[-1] = "\n".join(prev_lines + nxt_lines[drop_n:])
        else:
            merged_pages.append(nxt.strip())

    return "\n\n".join(p for p in merged_pages if p)


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [
            re.sub(r"\s+", " ", (cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    if not cleaned_rows:
        return ""
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _extract_page_pdfplumber(pdf_path: Path, page_idx: int) -> str:
    import pdfplumber  # type: ignore

    with pdfplumber.open(str(pdf_path)) as pdf:
        page = pdf.pages[page_idx]
        h = page.height
        w = page.width
        cropped = page.crop((0, h * 0.05, w, h * 0.95))
        tables = cropped.extract_tables(
            {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"}
        )
        if not tables:
            tables = cropped.extract_tables()
        parts: list[str] = []
        txt = cropped.extract_text(layout=False) or ""
        if txt.strip():
            parts.append(txt.strip())
        for tbl in tables or []:
            md_tbl = _table_to_markdown(tbl)
            if md_tbl:
                parts.append(md_tbl)
        return "\n\n".join(parts)


def _detect_diagram_pages_fitz(pdf_path: Path, max_diagrams: int = 4) -> list[PageImage]:
    """Rasterize PDF pages that contain large diagrams (BPMN/Sequence/UI) or scanned text."""
    try:
        import fitz  # type: ignore
    except ImportError:
        return []

    images: list[PageImage] = []
    doc = fitz.open(str(pdf_path))
    try:
        for idx, page in enumerate(doc):
            if len(images) >= max_diagrams:
                break
            page_area = max(page.rect.width * page.rect.height, 1.0)
            text_len = len((page.get_text("text") or "").strip())
            img_info = page.get_image_info(xrefs=True)
            large_img = False
            for info in img_info:
                bbox = info.get("bbox")
                if bbox:
                    area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                    if area / page_area >= 0.15:
                        large_img = True
                        break
            reason = ""
            if text_len < 50:
                reason = "Мало текстового слоя (<50 символов) — возможный скан или схема"
            elif large_img:
                reason = "Обнаружена крупная графика (>=15% площади страницы — BPMN/Sequence/UI)"
            if reason:
                pix = page.get_pixmap(dpi=150)
                b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                images.append(
                    PageImage(page_number=idx + 1, reason=reason, png_bytes_b64=b64)
                )
    finally:
        doc.close()
    return images


def _parse_pdf(path: Path) -> tuple[str, str, int, list[PageImage], list[str]]:
    warnings: list[str] = []
    diagram_pages = _detect_diagram_pages_fitz(path)

    # Tier 1: pymupdf4llm (primary) + targeted pdfplumber fallback
    try:
        import pymupdf4llm  # type: ignore

        chunks = pymupdf4llm.to_markdown(
            str(path),
            page_chunks=True,
            header=False,
            footer=False,
            table_strategy="lines_strict",
            force_text=True,
        )
        pages_md: list[str] = []
        used_plumber = False
        for idx, ch in enumerate(chunks):
            md = ch.get("text", "") if isinstance(ch, dict) else str(ch)
            if _is_broken_markdown_table(md):
                try:
                    fb = _extract_page_pdfplumber(path, idx)
                    if fb:
                        md = fb
                        used_plumber = True
                        warnings.append(
                            f"Страница {idx + 1}: применён fallback на pdfplumber из-за сложной таблицы/кодировки."
                        )
                except Exception as exc:
                    warnings.append(f"Страница {idx + 1}: fallback pdfplumber недоступен ({exc}).")
            pages_md.append(md)

        parser_label = "pymupdf4llm + pdfplumber(fallback)" if used_plumber else "pymupdf4llm"
        return _stitch_cross_page_tables(pages_md), parser_label, len(chunks), diagram_pages, warnings
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"pymupdf4llm завершился ошибкой ({exc}), переход на резервный парсер.")

    # Tier 2: pdfplumber
    try:
        import pdfplumber  # type: ignore

        pages_md = []
        with pdfplumber.open(str(path)) as pdf:
            page_count = len(pdf.pages)
            for idx in range(page_count):
                pages_md.append(_extract_page_pdfplumber(path, idx))
        return _stitch_cross_page_tables(pages_md), "pdfplumber", page_count, diagram_pages, warnings
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"pdfplumber завершился ошибкой ({exc}), переход на pypdf.")

    # Tier 3: pypdf (lightweight universal fallback)
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_txt: list[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text(extraction_mode="plain") or ""
        except TypeError:
            txt = page.extract_text() or ""
        pages_txt.append(txt.strip())
    warnings.append(
        "Использован резервный парсер pypdf (установите pymupdf4llm и pdfplumber для наивысшей точности PDF-таблиц)."
    )
    return "\n\n".join(pages_txt), "pypdf (fallback)", len(reader.pages), diagram_pages, warnings


def _parse_docx(path: Path) -> tuple[str, str, int, list[str]]:
    """Parse DOCX preserving exact interleaved order of paragraphs and tables via XML body."""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            style_name = (p.style.name or "").lower() if p.style else ""
            if "heading 1" in style_name or "заголовок 1" in style_name:
                blocks.append(f"# {text}")
            elif "heading 2" in style_name or "заголовок 2" in style_name:
                blocks.append(f"## {text}")
            elif "heading 3" in style_name or "заголовок 3" in style_name:
                blocks.append(f"### {text}")
            elif "heading 4" in style_name or "заголовок 4" in style_name:
                blocks.append(f"#### {text}")
            else:
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in tbl.rows]
            md_tbl = _table_to_markdown(rows)
            if md_tbl:
                blocks.append(md_tbl)

    return "\n\n".join(blocks), "python-docx (XML order)", 1, []


def parse_document(file_path: str | Path) -> ParsedDocument:
    """Ingest Markdown, PDF, DOCX, or TXT and return a normalized ParsedDocument."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Файл требований не найден: {path}")

    raw_bytes = path.read_bytes()
    digest = _sha256_bytes(raw_bytes)
    suffix = path.suffix.lower()
    diagram_pages: list[PageImage] = []
    warnings: list[str] = []

    if suffix in {".md", ".markdown", ".txt"}:
        text = raw_bytes.decode("utf-8", errors="replace")
        parser_used = "markdown/text (native)"
        page_count = 1
    elif suffix == ".pdf":
        text, parser_used, page_count, diagram_pages, warnings = _parse_pdf(path)
    elif suffix == ".docx":
        text, parser_used, page_count, warnings = _parse_docx(path)
    else:
        raise ValueError(
            f"Неподдерживаемый формат файла '{suffix}'. Поддерживаются: .md, .pdf, .docx, .txt"
        )

    normalized = _clean_text(text)
    lines = normalized.splitlines()

    return ParsedDocument(
        file_name=path.name,
        file_path=str(path),
        file_format=suffix.lstrip(".") or "txt",
        sha256=digest,
        parser_used=parser_used,
        page_count=page_count,
        normalized_text=normalized,
        lines=lines,
        diagram_pages=diagram_pages,
        parse_warnings=warnings,
    )
