from bisect import bisect_left, bisect_right
from pathlib import Path
from unicodedata import normalize

import pymupdf

from app.services.extraction import ocr_page


def normalize_pdf_text(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().replace("\u00ad", "").split())


def highlight_passages(
    page: pymupdf.Page, passages: list[tuple[str, int, int]]
) -> None:
    words = page.get_text("words")
    if not words and (ocr := ocr_page(page)) is not None:
        words = page.get_text("words", textpage=ocr)
    parts = [normalize_pdf_text(word[4]) for word in words]
    offsets = [0]
    for part in parts:
        offsets.append(offsets[-1] + len(part))
    page_text = "".join(parts)

    selected_words: set[int] = set()
    extra_quads = []
    for text, start, end in passages:
        chunk = normalize_pdf_text(text)
        excerpt = normalize_pdf_text(text[start:end])
        if not excerpt:
            continue

        chunk_position = page_text.find(chunk)
        if chunk_position >= 0:
            excerpt_start = chunk_position + len(normalize_pdf_text(text[:start]))
        else:
            excerpt_start = page_text.find(excerpt)
        if excerpt_start < 0:
            phrase = " ".join(text[start:end].split())
            extra_quads.extend(page.search_for(phrase, quads=True))
            continue

        first_word = bisect_right(offsets, excerpt_start) - 1
        last_word = bisect_left(offsets, excerpt_start + len(excerpt))
        selected_words.update(range(first_word, last_word))

    rectangles: list[pymupdf.Rect] = []
    previous_line = None
    previous_index = -2
    for index in sorted(selected_words):
        word = words[index]
        line = word[5:7]
        rectangle = pymupdf.Rect(word[:4])
        if line == previous_line and index == previous_index + 1:
            rectangles[-1] |= rectangle
        else:
            rectangles.append(rectangle)
        previous_line, previous_index = line, index

    quads = [rectangle.quad for rectangle in rectangles] + extra_quads
    if quads:
        annotation = page.add_highlight_annot(quads)
        annotation.update(opacity=0.45)


def citation_pdf(
    path: Path, page_number: int, passages: list[tuple[str, int, int]]
) -> bytes:
    with pymupdf.open(path, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("This PDF is password-protected.")
        if not 1 <= page_number <= pdf.page_count:
            raise IndexError("That page is no longer available.")
        page = pdf[page_number - 1]
        highlight_passages(page, passages)
        pdf.xref_set_key(pdf.pdf_catalog(), "OpenAction", f"[{page.xref} 0 R /Fit]")
        return pdf.tobytes(deflate=True)
