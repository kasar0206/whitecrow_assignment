"""Data types passed between the ingestion steps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.config import SourceDocument


@dataclass(frozen=True)
class Block:
    """A paragraph-like text block outside any detected table."""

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
    """A visual row (lines at the same height) whose text is entirely bold.

    Headings are often split into two lines on one row, e.g. "5.2" and "Map".
    """

    page_pdf: int
    y0: float
    text: str


@dataclass(frozen=True)
class Figure:
    """A figure caption linked to the image saved from the same page (decision D5)."""

    page_pdf: int
    page_label: str
    y0: float
    figure_no: int
    caption: str
    image_path: str  # project-relative, forward slashes; "" if no image was found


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
    """A located heading. Content belongs to the last section that starts before it."""

    section_id: str  # e.g. "5.2", "2.10", "A.1.3", "Appendix A", or "" (e.g. "Executive Summary")
    label: str  # display form, e.g. "5.2 Map", "Appendix A: Descriptions of ..."
    path: str  # breadcrumb, e.g. "5. AI RMF Core > 5.2 Map"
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
    text: str  # what is embedded, searched and shown to the LLM (header included)
    ids: str = ""  # comma-separated RMF subcategory / GenAI action IDs in this chunk
    gai_risks: str = ""  # "; "-separated GAI risk tags (action tables)
    figure_no: int = 0
    image_path: str = ""

    def to_metadata(self) -> dict[str, str | int]:
        """Chroma metadata: every field except the text itself (no None values)."""
        data = asdict(self)
        data.pop("text")
        return data
