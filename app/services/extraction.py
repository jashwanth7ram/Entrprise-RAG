"""Bounded extraction helpers shared by ingestion and the citation viewer."""
import csv
import json
from pathlib import Path

import pymupdf

from app.core.config import settings
from app.services.state import CSV_CONTENT_TYPE, ProcessingState


class InvalidDocument(ValueError):
    pass


def ocr_page(page):
    # Use the same text coordinates when highlighting scanned pages.
    if not settings.OCR_ENABLED or not page.get_images():
        return None
    if page.rect.get_area() * (180 / 72) ** 2 > 16_000_000:
        raise InvalidDocument("This scan is too large for OCR.")
    try:
        return page.get_textpage_ocr(language="eng", dpi=180, full=True)
    except (RuntimeError, ValueError) as exc:
        raise InvalidDocument("OCR is unavailable. Check the English Tesseract installation.") from exc


def table_text(page: pymupdf.Page):
    # Include column labels alongside row values for native PDF tables.
    return "\n".join(t.to_markdown() for t in page.find_tables().tables)


def extract_records(state: ProcessingState):
    sections = []
    try:
        with Path(state["path"]).open(encoding="utf-8-sig", newline="") as stream:
            if state["content_type"] == CSV_CONTENT_TYPE:
                rows = csv.reader(stream, strict=True)
                headers = next(rows)
                if len(headers) < 2 or len(set(headers)) != len(headers) or not all(h.strip() for h in headers):
                    raise ValueError
                records = (dict(zip(headers, row, strict=True)) for row in rows if row)
            else:
                value = json.load(stream)
                if not value or not isinstance(value, (list, dict)):
                    raise ValueError
                records = value if isinstance(value, list) else [value]
            for i, record in enumerate(records, 1):
                if i > settings.MAX_CHUNKS:
                    raise InvalidDocument("Too many records. Split this file into smaller parts.")
                sections.append({"number": i, "text": json.dumps(record, ensure_ascii=False)})
    except InvalidDocument:
        raise
    except (csv.Error, ValueError, StopIteration, RecursionError) as exc:
        raise InvalidDocument("Use UTF-8 CSV with headers and matching rows, or a JSON object or array.") from exc
    if not sections:
        raise InvalidDocument("No data rows found.")
    return {"sections": sections}
