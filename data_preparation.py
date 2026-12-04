"""Part 1: prepare the documents (run once with `python main.py prepare`).

    download PDFs → parse pages → clean text → find sections → make chunks → save chunks.jsonl

Each step is one function below. Indexing the chunks into ChromaDB is done in
retrieval.py (``build_index``), because it needs the embedding model.
"""

from __future__ import annotations

import bisect
import json
import logging
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import pymupdf
import requests

from config import DOCUMENTS, PROJECT_ROOT, Settings, SourceDocument

logger = logging.getLogger(__name__)
CountTokens = Callable[[str], int]


# =========================================================================== data types


@dataclass(frozen=True)
class Block:
    """A paragraph-like text block outside any table."""

    page_pdf: int
    page_label: str
    x0: float
    y0: float
    x1: float
    text: str


@dataclass(frozen=True)
class TableRow:
    """One table row. ``cells`` holds (x0, text) for each non-empty cell, left to right."""

    page_pdf: int
    page_label: str
    y0: float
    cells: tuple[tuple[float, str], ...]


@dataclass(frozen=True)
class BoldRow:
    """A visual row whose text is entirely bold: a possible section heading."""

    page_pdf: int
    y0: float
    text: str


@dataclass(frozen=True)
class Figure:
    """A figure caption linked to the image saved from the same page."""

    page_pdf: int
    page_label: str
    y0: float
    figure_no: int
    caption: str
    image_path: str  # project-relative; "" if no image was found


@dataclass
class ParsedDocument:
    doc: SourceDocument
    blocks: list[Block] = field(default_factory=list)
    rows: list[TableRow] = field(default_factory=list)
    bold_rows: list[BoldRow] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    toc: list[tuple[int, str, int]] = field(default_factory=list)  # PDF bookmarks: (level, title, page)


@dataclass(frozen=True)
class Section:
    section_id: str  # e.g. "5.2", "A.1.3", "Appendix A", or "" (e.g. "Executive Summary")
    label: str  # e.g. "5.2 Map"
    path: str  # e.g. "5. AI RMF Core > 5.2 Map"
    page_pdf: int
    y0: float
    skip: bool = False  # content is not indexed (e.g. a reference list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    chunk_type: str  # "text" | "core_table" | "action_table" | "figure"
    section_id: str
    section_title: str
    section_path: str
    page_pdf: int
    page_label: str
    page_end_pdf: int
    page_end_label: str
    text: str  # what is embedded, searched and shown to the LLM (header line included)
    ids: str = ""  # comma-separated RMF subcategory / GenAI action IDs in this chunk
    gai_risks: str = ""  # "; "-separated GAI risk tags (action tables)
    figure_no: int = 0
    image_path: str = ""


def chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Chroma metadata: every field of the chunk except the text."""
    data = asdict(chunk)
    data.pop("text")
    return data


# =========================================================================== step 1: download the PDFs


def download_documents(settings: Settings, force: bool = False) -> None:
    """Download both PDFs into data/raw. A file is kept only if it is a real PDF with the right page count."""
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    for doc in DOCUMENTS:
        target = settings.raw_docs_dir / doc.filename
        if target.is_file() and not force:
            print(f"[skip] {doc.filename} already present ({check_pdf(target, doc)} pages)")
            continue
        print(f"[download] {doc.url}")
        tmp = target.with_suffix(".part")
        with requests.get(doc.url, stream=True, timeout=60,
                          headers={"User-Agent": "nist-ai-rmf-rag-assignment/0.1"}) as response:
            response.raise_for_status()
            with tmp.open("wb") as handle:
                for block in response.iter_content(chunk_size=1 << 16):
                    handle.write(block)
        try:
            pages = check_pdf(tmp, doc)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(target)
        print(f"[done] {doc.filename}: {pages} pages")


def check_pdf(path: Path, doc: SourceDocument) -> int:
    with path.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise ValueError(f"{path.name} is not a PDF (the server may have returned an HTML page).")
    with pymupdf.open(path) as pdf:
        pages = pdf.page_count
    if pages != doc.expected_pages:
        raise ValueError(f"{path.name} has {pages} pages, expected {doc.expected_pages} (a new NIST revision?).")
    return pages


# =========================================================================== step 2: clean text

_HYPHEN_BREAK_LOWER = re.compile(r"([a-z])-\n([a-z])")  # "orga-\nnizational" -> "organizational"
_HYPHEN_BREAK_OTHER = re.compile(r"-\n")  # "Human-\nAI" -> "Human-AI", "GV-\n1.1" -> "GV-1.1"
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """One clean line: ligatures folded (NFKC), line-break hyphens undone, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text).replace("­", "")
    text = _HYPHEN_BREAK_LOWER.sub(r"\1\2", text)
    text = _HYPHEN_BREAK_OTHER.sub("-", text)
    return _WHITESPACE.sub(" ", text).strip()


def heading_key(text: str) -> str:
    return clean_text(text).lower()


# =========================================================================== step 3: parse the PDF
#
# Measured on these PDFs:
# * Running headers and page numbers are removed by position AND pattern (GenAI
#   footnotes sit just above the page number, so position alone is unsafe).
# * A text block is "inside a table" only if its centre is in the table box.
# * AI RMF tables are read from text blocks (in make_chunks), not with find_tables().

HEADER_ZONE_Y1 = 55.0
FOOTER_ZONE_Y0 = 700.0
RUNNING_HEADER = re.compile(r"^(NIST AI \d+-\d+|AI RMF \d+\.\d+)$")
PAGE_NUMBER = re.compile(r"^(?:Page\s+)?(\d+|[ivxlcdm]+)$", re.IGNORECASE)
FIGURE_CAPTION = re.compile(r"^Fig\. (\d+)\.")
GAI_SUBCATEGORY_LINE = re.compile(r"^(GOVERN|MAP|MEASURE|MANAGE) \d+\.\d+:")
GAI_ACTOR_TASKS_LINE = re.compile(r"^AI Actor Tasks:")
SAME_ROW_TOLERANCE = 2.5  # points: lines closer than this vertically form one visual row
BOLD_FLAG = 16


def parse_pdf(doc: SourceDocument, pdf_path: Path, figures_dir: Path) -> ParsedDocument:
    """Read every page: text blocks, table rows, bold rows (headings) and figures."""
    parsed = ParsedDocument(doc=doc)
    figures_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as pdf:
        parsed.toc = [(level, title, page) for level, title, page, *_ in pdf.get_toc()]
        for page in pdf:
            _parse_page(pdf, page, parsed, figures_dir)
    return parsed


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
    """The printed page number: footer text first, then the PDF's page label."""
    for line in lines:
        if line["bbox"][1] > FOOTER_ZONE_Y0 and (match := PAGE_NUMBER.match(_line_text(line).strip())):
            return match.group(1)
    return page.get_label() or str(page.number + 1)


def _save_largest_image(pdf: pymupdf.Document, page: pymupdf.Page, target_stem: Path) -> str:
    """Save the largest image on the page; return its path ("" if none)."""
    best_xref, best_area = None, 0.0
    for image in page.get_images(full=True):
        for rect in page.get_image_rects(image[0]):
            if rect.get_area() > best_area:
                best_xref, best_area = image[0], rect.get_area()
    if best_xref is None:
        return ""
    extracted = pdf.extract_image(best_xref)
    target = target_stem.with_suffix(f".{extracted['ext']}")
    target.write_bytes(extracted["image"])
    try:
        return target.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:  # a folder outside the project
        return target.resolve().as_posix()


def _parse_page(pdf: pymupdf.Document, page: pymupdf.Page, parsed: ParsedDocument, figures_dir: Path) -> None:
    doc = parsed.doc
    page_pdf = page.number + 1
    text_blocks = [b for b in page.get_text("dict", sort=True)["blocks"] if b["type"] == 0]
    all_lines = [line for block in text_blocks for line in block["lines"]]
    label = _page_label(page, all_lines)

    # 1. Tables (GenAI action tables only).
    table_rects: list[pymupdf.Rect] = []
    if doc.table_layout == "gai_actions":
        for table in page.find_tables().tables:
            table_rects.append(pymupdf.Rect(table.bbox))
            for row, values in zip(table.rows, table.extract()):
                cells = tuple((box[0], clean_text(value)) for box, value in zip(row.cells, values)
                              if box is not None and value and clean_text(value))
                if cells:
                    parsed.rows.append(TableRow(page_pdf, label, row.bbox[1], cells))

    # 2. Text blocks outside tables, and figure captions.
    for block in text_blocks:
        lines = [l for l in block["lines"] if not _is_page_furniture(_line_text(l), l["bbox"])]
        if not lines:
            continue
        x0, y0 = min(l["bbox"][0] for l in lines), min(l["bbox"][1] for l in lines)
        x1, y1 = max(l["bbox"][2] for l in lines), max(l["bbox"][3] for l in lines)
        if any(rect.contains(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)) for rect in table_rects):
            continue
        text = clean_text("\n".join(_line_text(l).rstrip() for l in lines))
        if not text:
            continue
        if caption := FIGURE_CAPTION.match(text):
            figure_no = int(caption.group(1))
            image_path = _save_largest_image(pdf, page, figures_dir / f"{doc.doc_id}-fig{figure_no}")
            parsed.figures.append(Figure(page_pdf, label, y0, figure_no, text, image_path))
        elif doc.table_layout == "gai_actions" and (GAI_SUBCATEGORY_LINE.match(text) or GAI_ACTOR_TASKS_LINE.match(text)):
            parsed.rows.append(TableRow(page_pdf, label, y0, ((x0, text),)))  # table line just outside the box
        else:
            parsed.blocks.append(Block(page_pdf, label, x0, y0, x1, text))

    # 3. Fully bold visual rows: heading candidates.
    parsed.bold_rows.extend(_bold_rows(page_pdf, all_lines))


def _bold_rows(page_pdf: int, lines: list[dict]) -> list[BoldRow]:
    """Group lines into visual rows by height; keep the rows where every line is bold."""
    candidates = sorted((l["bbox"][1], l["bbox"][0], _line_text(l), _is_bold(l))
                        for l in lines if not _is_page_furniture(_line_text(l), l["bbox"]))
    rows: list[BoldRow] = []
    group: list[tuple[float, float, str, bool]] = []

    def flush() -> None:
        if group and all(bold for *_, bold in group):
            text = clean_text(" ".join(t for _, _, t, _ in sorted(group, key=lambda g: g[1])))
            if text:
                rows.append(BoldRow(page_pdf, group[0][0], text))

    for candidate in candidates:
        if group and candidate[0] - group[0][0] > SAME_ROW_TOLERANCE:
            flush()
            group = []
        group.append(candidate)
    flush()
    return rows


# =========================================================================== step 4: find sections
#
# PDF bookmarks give reliable titles but not always reliable pages (all four AI RMF
# appendices point to PDF page 38). So each title is found in the text: the first
# fully bold row, after the previous heading, equal to the title without its number.

_SECTION_NUMBER = re.compile(r"^((?:[A-Z]\.)?\d+(?:\.\d+)*)\.?\s+")  # "5.2 ", "1. ", "A.1.3. "
_APPENDIX = re.compile(r"^(Appendix [A-Z])[.:]")
_MAX_TITLE_CONTINUATION_GAP = 40.0  # points between a title's first and second row


def _strip_number(key: str) -> str:
    return _SECTION_NUMBER.sub("", key, count=1)


def _section_id(heading: str) -> str:
    match = _SECTION_NUMBER.match(heading) or _APPENDIX.match(heading)
    return match.group(1) if match else ""


def _match_heading(rows: list[BoldRow], index: int, target: str) -> str | None:
    """The heading text if rows[index] (or it + the next row) equals ``target``."""
    row = rows[index]
    if _strip_number(heading_key(row.text)) == target:
        return row.text
    if index + 1 < len(rows):
        nxt = rows[index + 1]
        if nxt.page_pdf == row.page_pdf and 0 < nxt.y0 - row.y0 <= _MAX_TITLE_CONTINUATION_GAP:
            combined = clean_text(f"{row.text} {nxt.text}")
            if _strip_number(heading_key(combined)) == target:
                return combined
    return None


def find_sections(parsed: ParsedDocument) -> list[Section]:
    rows = sorted(parsed.bold_rows, key=lambda r: (r.page_pdf, r.y0))
    skip_titles = {heading_key(title) for title in parsed.doc.skip_sections}
    sections: list[Section] = []
    breadcrumb: list[tuple[int, str]] = []  # (bookmark level, label)
    start = 0  # headings appear in bookmark order: search forward only

    for level, title, _ in parsed.toc:
        title = clean_text(title)
        if not re.search(r"[A-Za-z]", title):
            continue  # junk bookmarks such as "1."
        target = _strip_number(title.lower())
        found = next(((i, h) for i in range(start, len(rows))
                      if (h := _match_heading(rows, i, target)) is not None), None)
        if found is None:
            logger.warning("%s: heading %r not found in the text", parsed.doc.doc_id, title)
            continue
        index, heading = found
        breadcrumb = [item for item in breadcrumb if item[0] < level] + [(level, heading)]
        sections.append(Section(_section_id(heading), heading, " > ".join(label for _, label in breadcrumb),
                                rows[index].page_pdf, rows[index].y0, heading_key(title) in skip_titles))
        start = index + 1
    return sections


def section_at(sections: list[Section], page_pdf: int, y0: float) -> Section | None:
    """The section that contains a position (page, y). ``sections`` must be sorted by position."""
    keys = [(s.page_pdf, s.y0) for s in sections]
    index = bisect.bisect_right(keys, (page_pdf, y0 + 0.5)) - 1
    return sections[index] if index >= 0 else None


# =========================================================================== step 5: make chunks
#
# Chunk types: "text" (~400 tokens, whole sentences, ~60 tokens overlap),
# "core_table" (one RMF category + its subcategories), "action_table" (one GenAI
# subcategory + its actions) and "figure" (caption linked to the saved image).
# Every chunk starts with a "[document > section path]" header: measured, it lifts
# the reranker score of the right passage from 0.73 to 0.999.

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(•“\"])")


@dataclass(frozen=True)
class Unit:
    """The smallest piece put into a chunk: a sentence or a table item."""

    text: str
    page_pdf: int
    page_label: str
    new_paragraph: bool = False
    item_id: str = ""  # table entry this text belongs to (kept when a unit is split)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def compose(prefix: str, units: list[Unit]) -> str:
    """Chunk text: the header line, then the units (a new paragraph starts on a new line)."""
    body = ""
    for i, unit in enumerate(units):
        body = unit.text if i == 0 else body + ("\n" if unit.new_paragraph else " ") + unit.text
    return f"{prefix}\n{body}"


def _split_to_fit(unit: Unit, fits: Callable[[list[Unit]], bool]) -> list[Unit]:
    """Split a unit that is too long on its own: by sentence, then by word."""
    if fits([unit]):
        return [unit]
    sentences = split_sentences(unit.text)
    if len(sentences) > 1:
        pieces = [replace(unit, text=s, new_paragraph=unit.new_paragraph and i == 0) for i, s in enumerate(sentences)]
        return [p for piece in pieces for p in _split_to_fit(piece, fits)]
    pieces, words = [], []
    for word in unit.text.split():
        if words and not fits([replace(unit, text=" ".join([*words, word]))]):
            pieces.append(replace(unit, text=" ".join(words), new_paragraph=not pieces and unit.new_paragraph))
            words = [word]
        else:
            words.append(word)
    if words:
        pieces.append(replace(unit, text=" ".join(words), new_paragraph=not pieces and unit.new_paragraph))
    return pieces


def _overlap_tail(units: list[Unit], count_tokens: CountTokens, overlap_tokens: int) -> list[Unit]:
    """Last whole units (<= overlap_tokens) to repeat at the start of the next chunk."""
    tail: list[Unit] = []
    total = 0
    for unit in reversed(units):
        total += count_tokens(unit.text) - 2  # minus [CLS]/[SEP]
        if total > overlap_tokens:
            break
        tail.insert(0, unit)
    if len(tail) >= len(units):  # never repeat a whole chunk
        return []
    return [replace(u, new_paragraph=False) if i == 0 else u for i, u in enumerate(tail)]


def pack_units(units: list[Unit], prefix: str, count_tokens: CountTokens,
               max_tokens: int, overlap_tokens: int = 0) -> list[list[Unit]]:
    """Group units into chunks whose full text is at most ``max_tokens``."""

    def fits(candidate: list[Unit]) -> bool:
        return count_tokens(compose(prefix, candidate)) <= max_tokens

    parts: list[list[Unit]] = []
    current: list[Unit] = []
    for piece in [p for unit in units for p in _split_to_fit(unit, fits)]:
        if current and not fits([*current, piece]):
            parts.append(current)
            current = _overlap_tail(current, count_tokens, overlap_tokens)
            if current and not fits([*current, piece]):
                current = []
        current.append(piece)
    if current:
        parts.append(current)
    return parts


@dataclass
class TableItem:
    """An RMF subcategory or a GenAI action."""

    item_id: str
    text: str
    page_pdf: int
    page_label: str
    risks: str = ""


@dataclass
class TableGroup:
    """An RMF category (with subcategories) or a GenAI subcategory (with actions)."""

    group_id: str
    text: str
    page_pdf: int
    page_label: str
    y0: float
    items: list[TableItem] = field(default_factory=list)
    actor_tasks: str = ""


_RMF_CATEGORY = re.compile(r"^(GOVERN|MAP|MEASURE|MANAGE) (\d+):")
_RMF_SUBCATEGORY = re.compile(r"^(GOVERN|MAP|MEASURE|MANAGE) (\d+\.\d+):")
_RMF_TABLE_NOISE = re.compile(r"^(Table \d+: Categories and subcategories for the \w+ function\.( \(Continued\))?"
                              r"|Categories Subcategories|Continued on next page)$")
_RMF_LEFT_COLUMN_MAX_X1 = 200.0  # category column (measured x ≈ 96–185)
_RMF_RIGHT_COLUMN_MIN_X0 = 195.0  # subcategory column (measured x ≈ 207–516)


def parse_rmf_core_tables(blocks: list[Block]) -> tuple[list[TableGroup], list[Block]]:
    """Split AI RMF blocks into Core-table categories and the remaining prose blocks.

    A block starting with "MAP 1.1:" is a subcategory, "MAP 1:" a category. A block with
    no ID continues the previous entry of its column. The first full-width block ends the
    table. Subcategories are attached to their category by ID, not by reading order.
    """
    categories: dict[str, TableGroup] = {}
    subcategories: list[TableItem] = []
    prose: list[Block] = []
    last_category: TableGroup | None = None
    last_subcategory: TableItem | None = None
    in_table = False
    for block in blocks:
        text = block.text
        if _RMF_TABLE_NOISE.match(text):
            continue
        if match := _RMF_SUBCATEGORY.match(text):
            last_subcategory = TableItem(f"{match.group(1)} {match.group(2)}", text, block.page_pdf, block.page_label)
            subcategories.append(last_subcategory)
            in_table = True
        elif match := _RMF_CATEGORY.match(text):
            last_category = TableGroup(f"{match.group(1)} {match.group(2)}", text,
                                       block.page_pdf, block.page_label, block.y0)
            categories[last_category.group_id] = last_category
            in_table = True
        elif in_table and last_category and block.x1 <= _RMF_LEFT_COLUMN_MAX_X1:
            last_category.text += f" {text}"
        elif in_table and last_subcategory and block.x0 >= _RMF_RIGHT_COLUMN_MIN_X0:
            last_subcategory.text += f" {text}"
        else:
            in_table = False
            prose.append(block)

    for item in subcategories:
        category_id = item.item_id.rsplit(".", 1)[0]  # "MAP 1.1" -> "MAP 1"
        if category_id not in categories:
            raise ValueError(f"{item.item_id} has no category {category_id!r} in the text")
        categories[category_id].items.append(item)
    return list(categories.values()), prose


_GAI_ACTION_ID = re.compile(r"^(GV|MP|MS|MG)-\d+\.\d+-\d{3}$")
_GAI_SUBCATEGORY = re.compile(r"^((?:GOVERN|MAP|MEASURE|MANAGE) \d+\.\d+):")
_GAI_RISK_COLUMN_MIN_X0 = 400.0  # "GAI Risks" column (measured x ≈ 432)


def parse_gai_action_tables(rows: list[TableRow]) -> list[TableGroup]:
    """Group GenAI table rows into subcategories with their suggested actions.

    Row kinds: subcategory header, column header, action (ID | text | risks),
    "AI Actor Tasks: ...", or a continuation of the previous row (page break).
    """
    groups: list[TableGroup] = []
    last = ""  # kind of the latest row: "header" | "action" | "actors"
    for row in sorted(rows, key=lambda r: (r.page_pdf, r.y0)):
        texts = [text for _, text in row.cells]
        first = texts[0]
        if "GAI Risks" in texts:
            continue  # column header
        if match := _GAI_SUBCATEGORY.match(first):
            groups.append(TableGroup(match.group(1), " ".join(texts), row.page_pdf, row.page_label, row.y0))
            last = "header"
            continue
        if not groups:
            continue
        group = groups[-1]
        action_text = " ".join(t for x, t in row.cells[1:] if x < _GAI_RISK_COLUMN_MIN_X0)
        risk_text = " ".join(t for x, t in row.cells[1:] if x >= _GAI_RISK_COLUMN_MIN_X0)
        if _GAI_ACTION_ID.match(first):
            group.items.append(TableItem(first, action_text, row.page_pdf, row.page_label, risk_text))
            last = "action"
        elif GAI_ACTOR_TASKS_LINE.match(first):
            group.actor_tasks = " ".join(texts)
            last = "actors"
        elif last == "action":  # continuation: the first cell belongs to the text or the risks
            item = group.items[-1]
            if row.cells[0][0] < _GAI_RISK_COLUMN_MIN_X0:
                action_text = " ".join(filter(None, [first, action_text]))
            else:
                risk_text = " ".join(filter(None, [first, risk_text]))
            item.text = " ".join(filter(None, [item.text, action_text]))
            item.risks = " ".join(filter(None, [item.risks, risk_text]))
        elif last == "actors":
            group.actor_tasks += " " + " ".join(texts)
        else:  # the subcategory statement continues
            group.text += " " + " ".join(texts)
    return groups


def _unique_risks(items: Iterable[TableItem]) -> str:
    seen: dict[str, None] = {}
    for item in items:
        for risk in item.risks.split(";"):
            if risk.strip():
                seen.setdefault(risk.strip(), None)
    return "; ".join(seen)


def make_chunks(parsed: ParsedDocument, sections: list[Section], count_tokens: CountTokens,
                settings: Settings) -> list[Chunk]:
    sections = sorted(sections, key=lambda s: (s.page_pdf, s.y0))
    heading_texts = {heading_key(s.label) for s in sections}
    short = parsed.doc.short_name
    chunks: list[Chunk] = []

    def section_of(page_pdf: int, y0: float) -> Section | None:
        section = section_at(sections, page_pdf, y0)
        return None if section is None or section.skip else section

    def new_chunk(chunk_type: str, section: Section, prefix: str, units: list[Unit], **extra) -> Chunk:
        return Chunk(chunk_id="", doc_id=parsed.doc.doc_id, doc_name=parsed.doc.doc_name, chunk_type=chunk_type,
                     section_id=section.section_id, section_title=section.label, section_path=section.path,
                     page_pdf=units[0].page_pdf, page_label=units[0].page_label,
                     page_end_pdf=units[-1].page_pdf, page_end_label=units[-1].page_label,
                     text=compose(prefix, units), **extra)

    # Figures: caption chunk linked to the saved image.
    for figure in parsed.figures:
        if section := section_of(figure.page_pdf, figure.y0):
            unit = Unit(figure.caption, figure.page_pdf, figure.page_label)
            chunks.append(new_chunk("figure", section, f"[{short} > {section.path} > Figure {figure.figure_no}]",
                                    [unit], figure_no=figure.figure_no, image_path=figure.image_path))

    # Tables.
    prose_blocks = parsed.blocks
    if parsed.doc.table_layout == "rmf_core":
        groups, prose_blocks = parse_rmf_core_tables(parsed.blocks)
        table_type = "core_table"
    else:
        groups = parse_gai_action_tables(parsed.rows)
        table_type = "action_table"

    for group in groups:
        section = section_of(group.page_pdf, group.y0)
        if section is None:
            continue
        prefix = f"[{short} > {section.path} > {group.group_id}]\n{group.text}"
        items = {item.item_id: item for item in group.items}
        units = []
        if group.actor_tasks:
            units.append(Unit(group.actor_tasks, group.page_pdf, group.page_label, new_paragraph=True))
        for item in group.items:
            text = item.text  # an RMF subcategory already starts with its ID
            if table_type == "action_table":
                text = f"{item.item_id}: {item.text}" + (f" (GAI risks: {item.risks})" if item.risks else "")
            units.append(Unit(text, item.page_pdf, item.page_label, new_paragraph=True, item_id=item.item_id))
        if not units:  # a group without items still gets a chunk
            units = [Unit(group.text, group.page_pdf, group.page_label)]
            prefix = f"[{short} > {section.path} > {group.group_id}]"
        for part in pack_units(units, prefix, count_tokens, settings.table_chunk_max_tokens):
            part_ids = list(dict.fromkeys(u.item_id for u in part if u.item_id))
            chunks.append(new_chunk(table_type, section, prefix, part, ids=", ".join([group.group_id, *part_ids]),
                                    gai_risks=_unique_risks(items[i] for i in part_ids)))

    # Prose: consecutive blocks of one section are chunked together.
    run: list[Block] = []
    run_section: Section | None = None

    def flush() -> None:
        if not run or run_section is None:
            return
        units = [Unit(sentence, block.page_pdf, block.page_label, new_paragraph=(i == 0))
                 for block in run for i, sentence in enumerate(split_sentences(block.text))]
        prefix = f"[{short} > {run_section.path}]"
        for part in pack_units(units, prefix, count_tokens, settings.chunk_max_tokens, settings.chunk_overlap_tokens):
            chunks.append(new_chunk("text", run_section, prefix, part))

    for block in prose_blocks:
        section = section_of(block.page_pdf, block.y0)
        if section is None or heading_key(block.text) in heading_texts:
            continue
        if section is not run_section:
            flush()
            run, run_section = [], section
        run.append(block)
    flush()

    # Readable IDs: <doc>-p<pdf page>-c<n>, numbered in page order.
    chunks.sort(key=lambda c: c.page_pdf)
    per_page: dict[int, int] = {}
    for chunk in chunks:
        per_page[chunk.page_pdf] = per_page.get(chunk.page_pdf, 0) + 1
        chunk.chunk_id = f"{parsed.doc.doc_id}-p{chunk.page_pdf:02d}-c{per_page[chunk.page_pdf]:02d}"
    return chunks


# =========================================================================== step 6: save chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """data/chunks.jsonl: the source of truth (easy to read; BM25 is built from it at start-up)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python main.py prepare")
    with path.open(encoding="utf-8") as handle:
        return [Chunk(**json.loads(line)) for line in handle if line.strip()]


# =========================================================================== all steps


def prepare_all_chunks(settings: Settings, count_tokens: CountTokens) -> list[Chunk]:
    """Parse both PDFs and return all chunks (figure images are saved to data/figures)."""
    chunks: list[Chunk] = []
    for doc in DOCUMENTS:
        pdf_path = settings.raw_docs_dir / doc.filename
        if not pdf_path.is_file():
            raise FileNotFoundError(f"{pdf_path} not found. Run: python main.py download")
        parsed = parse_pdf(doc, pdf_path, settings.figures_dir)
        chunks.extend(make_chunks(parsed, find_sections(parsed), count_tokens, settings))
    return chunks
