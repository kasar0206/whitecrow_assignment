"""Chunking by element type (decisions D4, D5).

Chunk types:
* ``text``         : prose, split within sections into ~400-token chunks
                     (whole sentences, ~60-token overlap).
* ``core_table``   : AI RMF Core tables, one chunk per category with its subcategories.
* ``action_table`` : GenAI Profile suggested actions, grouped under their parent
                     subcategory (e.g. GOVERN 1.3 with GV-1.3-001 ... GV-1.3-007).
* ``figure``       : a figure caption, linked to the saved image.

Every chunk starts with a ``[document > section path]`` header line. Phase 1
measured why: the reranker scored the passage answering "Which AI RMF function is
cross-cutting?" 0.73 without the header (ranked below a merely related passage)
and 0.999 with it.

Token counts come from the embedding model's own tokenizer, so no chunk exceeds
what BGE can embed (512 tokens).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

from app.config import Settings
from app.ingest.models import Block, Chunk, ParsedDocument, Section, TableRow
from app.ingest.sections import SectionIndex

CountTokens = Callable[[str], int]

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(•“\"])")


# --------------------------------------------------------------------------- packing


@dataclass(frozen=True)
class Unit:
    """Smallest piece of text placed in a chunk (a sentence or a table item)."""

    text: str
    page_pdf: int
    page_label: str
    new_paragraph: bool = False
    item_id: str = ""  # table entry this text belongs to (kept when a unit is split)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def compose(prefix: str, units: list[Unit]) -> str:
    """Chunk text: header line, then units (a new paragraph starts on a new line)."""
    body = ""
    for i, unit in enumerate(units):
        if i == 0:
            body = unit.text
        else:
            body += ("\n" if unit.new_paragraph else " ") + unit.text
    return f"{prefix}\n{body}"


def _split_to_fit(unit: Unit, fits: Callable[[list[Unit]], bool]) -> list[Unit]:
    """Split a unit that is too long on its own: by sentence, then by word."""
    if fits([unit]):
        return [unit]
    sentences = split_sentences(unit.text)
    if len(sentences) > 1:
        pieces = [replace(unit, text=s, new_paragraph=unit.new_paragraph and i == 0)
                  for i, s in enumerate(sentences)]
        return [p for piece in pieces for p in _split_to_fit(piece, fits)]

    pieces, words = [], []
    for word in unit.text.split():
        candidate = replace(unit, text=" ".join([*words, word]))
        if words and not fits([candidate]):
            pieces.append(replace(unit, text=" ".join(words), new_paragraph=not pieces and unit.new_paragraph))
            words = [word]
        else:
            words.append(word)
    if words:
        pieces.append(replace(unit, text=" ".join(words), new_paragraph=not pieces and unit.new_paragraph))
    return pieces


def _overlap_tail(units: list[Unit], count_tokens: CountTokens, overlap_tokens: int) -> list[Unit]:
    """Trailing whole units (≤ overlap_tokens) to repeat at the start of the next chunk."""
    tail: list[Unit] = []
    total = 0
    for unit in reversed(units):
        total += count_tokens(unit.text) - 2  # minus [CLS]/[SEP]
        if total > overlap_tokens:
            break
        tail.insert(0, unit)
    # Never repeat a whole chunk; the repeated text is a continuation, not a new paragraph.
    if len(tail) >= len(units):
        return []
    return [replace(u, new_paragraph=False) if i == 0 else u for i, u in enumerate(tail)]


def pack_units(
    units: list[Unit],
    prefix: str,
    count_tokens: CountTokens,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[list[Unit]]:
    """Greedily group units into chunks whose full text is at most ``max_tokens``."""

    def fits(candidate: list[Unit]) -> bool:
        return count_tokens(compose(prefix, candidate)) <= max_tokens

    pieces = [piece for unit in units for piece in _split_to_fit(unit, fits)]
    parts: list[list[Unit]] = []
    current: list[Unit] = []
    for piece in pieces:
        if current and not fits([*current, piece]):
            parts.append(current)
            current = _overlap_tail(current, count_tokens, overlap_tokens)
            if current and not fits([*current, piece]):
                current = []
        current.append(piece)
    if current:
        parts.append(current)
    return parts


# --------------------------------------------------------------------------- table parsing


@dataclass
class _Item:
    """A table entry: an RMF subcategory or a GenAI action."""

    item_id: str
    text: str
    page_pdf: int
    page_label: str
    risks: str = ""


@dataclass
class _Group:
    """An RMF category (with subcategories) or a GenAI subcategory (with actions)."""

    group_id: str
    text: str
    page_pdf: int
    page_label: str
    y0: float
    items: list[_Item] = field(default_factory=list)
    actor_tasks: str = ""


_RMF_CATEGORY = re.compile(r"^(GOVERN|MAP|MEASURE|MANAGE) (\d+):")
_RMF_SUBCATEGORY = re.compile(r"^(GOVERN|MAP|MEASURE|MANAGE) (\d+\.\d+):")
_RMF_TABLE_NOISE = re.compile(
    r"^(Table \d+: Categories and subcategories for the \w+ function\.( \(Continued\))?"
    r"|Categories Subcategories|Continued on next page)$"
)
_RMF_LEFT_COLUMN_MAX_X1 = 200.0  # category column (measured x ≈ 96–185)
_RMF_RIGHT_COLUMN_MIN_X0 = 195.0  # subcategory column (measured x ≈ 207–516)


def parse_rmf_core_tables(blocks: list[Block]) -> tuple[list[_Group], list[Block]]:
    """Split AI RMF blocks into Core-table categories and remaining prose blocks.

    Each subcategory is its own text block starting with its ID ("MAP 1.1: ...");
    each category is a block in the narrow left column ("MAP 1: ..."). A block in
    either column that has no ID continues the previous entry of that column
    (e.g. across a page break). The first full-width block ends the table.

    Subcategories are attached to their category by ID ("MAP 1.1" -> "MAP 1"),
    not by reading order: the two columns start on the same row, so their
    order is not reliable.
    """
    categories: dict[str, _Group] = {}
    subcategories: list[_Item] = []
    prose: list[Block] = []
    last_category: _Group | None = None
    last_subcategory: _Item | None = None
    in_table = False
    for block in blocks:
        text = block.text
        if _RMF_TABLE_NOISE.match(text):
            continue
        if match := _RMF_SUBCATEGORY.match(text):
            last_subcategory = _Item(f"{match.group(1)} {match.group(2)}", text,
                                     block.page_pdf, block.page_label)
            subcategories.append(last_subcategory)
            in_table = True
        elif match := _RMF_CATEGORY.match(text):
            last_category = _Group(f"{match.group(1)} {match.group(2)}", text,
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
_GAI_ACTOR_TASKS = re.compile(r"^AI Actor Tasks:")
_GAI_RISK_COLUMN_MIN_X0 = 400.0  # "GAI Risks" column (measured x ≈ 432)


def parse_gai_action_tables(rows: list[TableRow]) -> list[_Group]:
    """Group GenAI table rows into subcategories with their suggested actions.

    Row kinds: subcategory header ("GOVERN 1.3: ..."), column header ("... GAI Risks"),
    action ("GV-1.3-001" | action text | risk tags), "AI Actor Tasks: ...", or a
    continuation of the previous row (a long cell split by a page break).
    """
    groups: list[_Group] = []
    last = ""  # kind of the most recent row: "header" | "action" | "actors"
    for row in sorted(rows, key=lambda r: (r.page_pdf, r.y0)):
        texts = [text for _, text in row.cells]
        first = texts[0]
        if "GAI Risks" in texts:
            continue  # column header
        if match := _GAI_SUBCATEGORY.match(first):
            groups.append(_Group(match.group(1), " ".join(texts), row.page_pdf, row.page_label, row.y0))
            last = "header"
            continue
        if not groups:
            continue  # nothing table-like before the first subcategory
        group = groups[-1]
        action_text = " ".join(t for x, t in row.cells[1:] if x < _GAI_RISK_COLUMN_MIN_X0)
        risk_text = " ".join(t for x, t in row.cells[1:] if x >= _GAI_RISK_COLUMN_MIN_X0)
        if _GAI_ACTION_ID.match(first):
            group.items.append(_Item(first, action_text, row.page_pdf, row.page_label, risk_text))
            last = "action"
        elif _GAI_ACTOR_TASKS.match(first):
            group.actor_tasks = " ".join(texts)
            last = "actors"
        elif last == "action":
            item = group.items[-1]
            first_x = row.cells[0][0]
            # In a continuation row the first cell is part of the text or the risks.
            if first_x < _GAI_RISK_COLUMN_MIN_X0:
                action_text = " ".join(filter(None, [first, action_text]))
            else:
                risk_text = " ".join(filter(None, [first, risk_text]))
            item.text = " ".join(filter(None, [item.text, action_text]))
            item.risks = " ".join(filter(None, [item.risks, risk_text]))
        elif last == "actors":
            group.actor_tasks += " " + " ".join(texts)
        else:  # last == "header": the subcategory statement continues
            group.text += " " + " ".join(texts)
    return groups


# --------------------------------------------------------------------------- chunk building


def _unique_risks(items: Iterable[_Item]) -> str:
    seen: dict[str, None] = {}
    for item in items:
        for risk in item.risks.split(";"):
            if risk.strip():
                seen.setdefault(risk.strip(), None)
    return "; ".join(seen)


def _make_chunk(
    parsed: ParsedDocument, chunk_type: str, section: Section, prefix: str, units: list[Unit], **extra
) -> Chunk:
    return Chunk(
        chunk_id="",  # assigned once all chunks exist
        doc_id=parsed.doc.doc_id,
        doc_name=parsed.doc.doc_name,
        chunk_type=chunk_type,
        section_id=section.section_id,
        section_title=section.label,
        section_path=section.path,
        page_pdf=units[0].page_pdf,
        page_label=units[0].page_label,
        page_end_pdf=units[-1].page_pdf,
        page_end_label=units[-1].page_label,
        text=compose(prefix, units),
        **extra,
    )


def build_chunks(
    parsed: ParsedDocument,
    sections: list[Section],
    count_tokens: CountTokens,
    settings: Settings,
) -> list[Chunk]:
    index = SectionIndex(sections)
    short = parsed.doc.short_name
    chunks: list[Chunk] = []

    def section_of(page_pdf: int, y0: float) -> Section | None:
        section = index.at(page_pdf, y0)
        return None if section is None or section.skip else section

    # Figures (D5): caption chunk linked to the saved image.
    for figure in parsed.figures:
        section = section_of(figure.page_pdf, figure.y0)
        if section is None:
            continue
        unit = Unit(figure.caption, figure.page_pdf, figure.page_label)
        chunks.append(_make_chunk(
            parsed, "figure", section, f"[{short} > {section.path} > Figure {figure.figure_no}]",
            [unit], figure_no=figure.figure_no, image_path=figure.image_path,
        ))

    # Tables (D2, D4).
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
            text = item.text  # RMF subcategory text already starts with its ID
            if table_type == "action_table":
                text = f"{item.item_id}: {item.text}"
                if item.risks:
                    text += f" (GAI risks: {item.risks})"
            units.append(Unit(text, item.page_pdf, item.page_label,
                              new_paragraph=True, item_id=item.item_id))
        if not units:  # a group with no items still deserves a chunk
            units = [Unit(group.text, group.page_pdf, group.page_label)]
            prefix = f"[{short} > {section.path} > {group.group_id}]"
        for part in pack_units(units, prefix, count_tokens, settings.table_chunk_max_tokens):
            part_ids = list(dict.fromkeys(u.item_id for u in part if u.item_id))
            part_items = [items[item_id] for item_id in part_ids]
            ids = [group.group_id] + part_ids
            chunks.append(_make_chunk(
                parsed, table_type, section, prefix, part,
                ids=", ".join(ids), gai_risks=_unique_risks(part_items),
            ))

    # Prose (D4): consecutive blocks of one section are chunked together.
    run: list[Block] = []
    run_section: Section | None = None

    def flush() -> None:
        if not run or run_section is None:
            return
        units = [
            Unit(sentence, block.page_pdf, block.page_label, new_paragraph=(i == 0))
            for block in run
            for i, sentence in enumerate(split_sentences(block.text))
        ]
        prefix = f"[{short} > {run_section.path}]"
        for part in pack_units(units, prefix, count_tokens,
                               settings.chunk_max_tokens, settings.chunk_overlap_tokens):
            chunks.append(_make_chunk(parsed, "text", run_section, prefix, part))

    for block in prose_blocks:
        section = section_of(block.page_pdf, block.y0)
        if section is None or index.is_heading(block.text):
            continue
        if section is not run_section:
            flush()
            run, run_section = [], section
        run.append(block)
    flush()

    # Stable, readable IDs: <doc>-p<pdf page>-c<n>, numbered in page order.
    chunks.sort(key=lambda c: c.page_pdf)
    per_page: dict[int, int] = {}
    for chunk in chunks:
        per_page[chunk.page_pdf] = per_page.get(chunk.page_pdf, 0) + 1
        chunk.chunk_id = f"{parsed.doc.doc_id}-p{chunk.page_pdf:02d}-c{per_page[chunk.page_pdf]:02d}"
    return chunks
