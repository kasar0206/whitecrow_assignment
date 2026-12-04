"""PDF parsing with PyMuPDF (decisions D1, D2, D5, D8).

For each page this produces:
* ``Block``s: text blocks outside tables, with page running headers/footers removed;
* ``TableRow``s: rows of GenAI action tables (``table_layout == "gai_actions"``);
* ``BoldRow``s: fully bold visual rows, used later to locate section headings;
* ``Figure``s: "Fig. N." captions, linked to the image saved from the same page.

What was measured on these PDFs and why the code looks like this:
* Running headers ("NIST AI 100-1", "AI RMF 1.0") and page numbers are removed by
  position AND pattern. Position alone is unsafe: GenAI footnotes sit just above
  the page number.
* A text block counts as "inside a table" only if its centre is inside the table
  box. Two kinds of GenAI table lines (the "GOVERN 1.1: ..." subcategory header
  and "AI Actor Tasks: ...") have boxes that only overlap the table edge.
* AI RMF tables are NOT parsed with ``find_tables()``: it misses 13 of the 72
  subcategories, while text blocks contain all of them (handled in chunk.py).
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from app.config import PROJECT_ROOT, SourceDocument
from app.ingest.clean import normalize_text
from app.ingest.models import Block, BoldRow, Figure, ParsedDocument, TableRow

HEADER_ZONE_Y1 = 55.0  # running headers end above this y
FOOTER_ZONE_Y0 = 700.0  # page numbers start below this y
RUNNING_HEADER = re.compile(r"^(NIST AI \d+-\d+|AI RMF \d+\.\d+)$")
PAGE_NUMBER = re.compile(r"^(?:Page\s+)?(\d+|[ivxlcdm]+)$", re.IGNORECASE)
FIGURE_CAPTION = re.compile(r"^Fig\. (\d+)\.")
GAI_SUBCATEGORY_START = re.compile(r"^(GOVERN|MAP|MEASURE|MANAGE) \d+\.\d+:")
GAI_ACTOR_TASKS_START = re.compile(r"^AI Actor Tasks:")
SAME_ROW_TOLERANCE = 2.5  # points; lines closer than this vertically form one visual row
BOLD_FLAG = 16


def parse_document(doc: SourceDocument, pdf_path: Path, figures_dir: Path) -> ParsedDocument:
    parsed = ParsedDocument(doc=doc)
    figures_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as pdf:
        parsed.toc = [(level, title, page) for level, title, page, *_ in pdf.get_toc()]
        for page in pdf:
            _parse_page(pdf, page, parsed, figures_dir)
    return parsed


# --------------------------------------------------------------------------- helpers


def _line_text(line: dict) -> str:
    return "".join(span["text"] for span in line["spans"])


def _is_bold(line: dict) -> bool:
    spans = [span for span in line["spans"] if span["text"].strip()]
    return bool(spans) and all(span["flags"] & BOLD_FLAG for span in spans)


def _is_page_furniture(text: str, bbox: tuple[float, float, float, float]) -> bool:
    text = text.strip()
    if not text:
        return True
    if bbox[3] < HEADER_ZONE_Y1 and RUNNING_HEADER.match(text):
        return True
    return bbox[1] > FOOTER_ZONE_Y0 and bool(PAGE_NUMBER.match(text))


def _page_label(page: pymupdf.Page, lines: list[dict]) -> str:
    """The printed page number (decision D8): footer text first, then PDF page labels."""
    for line in lines:
        text = _line_text(line).strip()
        if line["bbox"][1] > FOOTER_ZONE_Y0:
            match = PAGE_NUMBER.match(text)
            if match:
                return match.group(1)
    return page.get_label() or str(page.number + 1)


def _project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:  # e.g. a temporary directory in tests
        return path.resolve().as_posix()


def _save_largest_image(pdf: pymupdf.Document, page: pymupdf.Page, target_stem: Path) -> str:
    """Save the largest image on the page; return its path ("" if the page has none)."""
    best_xref, best_area = None, 0.0
    for image in page.get_images(full=True):
        xref = image[0]
        for rect in page.get_image_rects(xref):
            if rect.get_area() > best_area:
                best_xref, best_area = xref, rect.get_area()
    if best_xref is None:
        return ""
    extracted = pdf.extract_image(best_xref)
    target = target_stem.with_suffix(f".{extracted['ext']}")
    target.write_bytes(extracted["image"])
    return _project_relative(target)


# --------------------------------------------------------------------------- per page


def _parse_page(
    pdf: pymupdf.Document, page: pymupdf.Page, parsed: ParsedDocument, figures_dir: Path
) -> None:
    doc = parsed.doc
    page_pdf = page.number + 1
    text_blocks = [b for b in page.get_text("dict", sort=True)["blocks"] if b["type"] == 0]
    all_lines = [line for block in text_blocks for line in block["lines"]]
    label = _page_label(page, all_lines)

    # 1. Tables (GenAI action tables only; see module docstring).
    table_rects: list[pymupdf.Rect] = []
    if doc.table_layout == "gai_actions":
        for table in page.find_tables().tables:
            table_rects.append(pymupdf.Rect(table.bbox))
            for row, values in zip(table.rows, table.extract()):
                cells = tuple(
                    (cell_box[0], normalize_text(value))
                    for cell_box, value in zip(row.cells, values)
                    if cell_box is not None and value and normalize_text(value)
                )
                if cells:
                    parsed.rows.append(TableRow(page_pdf, label, row.bbox[1], cells))

    # 2. Text blocks outside tables (and figure captions).
    for block in text_blocks:
        lines = [l for l in block["lines"] if not _is_page_furniture(_line_text(l), l["bbox"])]
        if not lines:
            continue
        x0 = min(l["bbox"][0] for l in lines)
        y0 = min(l["bbox"][1] for l in lines)
        x1 = max(l["bbox"][2] for l in lines)
        y1 = max(l["bbox"][3] for l in lines)
        centre = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if any(rect.contains(centre) for rect in table_rects):
            continue

        text = normalize_text("\n".join(_line_text(l).rstrip() for l in lines))
        if not text:
            continue

        caption = FIGURE_CAPTION.match(text)
        if caption:
            figure_no = int(caption.group(1))
            image_path = _save_largest_image(pdf, page, figures_dir / f"{doc.doc_id}-fig{figure_no}")
            parsed.figures.append(Figure(page_pdf, label, y0, figure_no, text, image_path))
            continue

        # GenAI table lines that sit just outside the detected table box.
        if doc.table_layout == "gai_actions" and (
            GAI_SUBCATEGORY_START.match(text) or GAI_ACTOR_TASKS_START.match(text)
        ):
            parsed.rows.append(TableRow(page_pdf, label, y0, ((x0, text),)))
            continue

        parsed.blocks.append(Block(page_pdf, label, x0, y0, x1, text))

    # 3. Fully bold visual rows: heading candidates for sections.py.
    parsed.bold_rows.extend(_bold_rows(page_pdf, all_lines))


def _bold_rows(page_pdf: int, lines: list[dict]) -> list[BoldRow]:
    """Group lines into visual rows by height; keep rows where every line is bold."""
    candidates = [
        (line["bbox"][1], line["bbox"][0], _line_text(line), _is_bold(line))
        for line in lines
        if not _is_page_furniture(_line_text(line), line["bbox"])
    ]
    candidates.sort()
    rows: list[BoldRow] = []
    group: list[tuple[float, float, str, bool]] = []

    def flush() -> None:
        if group and all(bold for *_, bold in group):
            text = normalize_text(" ".join(t for _, _, t, _ in sorted(group, key=lambda g: g[1])))
            if text:
                rows.append(BoldRow(page_pdf, group[0][0], text))

    for candidate in candidates:
        if group and candidate[0] - group[0][0] > SAME_ROW_TOLERANCE:
            flush()
            group = []
        group.append(candidate)
    flush()
    return rows
