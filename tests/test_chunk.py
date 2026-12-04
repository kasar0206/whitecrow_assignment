"""Chunking (decision D4): packing logic, table parsing, and the real corpus.

Run:  pytest tests/test_chunk.py -v
"""

from __future__ import annotations

import re

from app.ingest.chunk import (
    Unit,
    compose,
    pack_units,
    parse_gai_action_tables,
    parse_rmf_core_tables,
)
from app.ingest.index import load_chunks, save_chunks
from app.ingest.models import Block, TableRow


def word_count(text: str) -> int:
    """Stand-in tokenizer: words + 2 (like [CLS]/[SEP])."""
    return len(text.split()) + 2


def _units(*texts: str, page: int = 1) -> list[Unit]:
    return [Unit(t, page, str(page)) for t in texts]


# --------------------------------------------------------------------------- packing (pure logic)


def test_pack_respects_max_tokens():
    units = _units(*[f"Sentence number {i} has five words." for i in range(20)])
    parts = pack_units(units, "[H]", word_count, max_tokens=20)
    assert len(parts) > 1
    assert all(word_count(compose("[H]", part)) <= 20 for part in parts)
    assert [u.text for part in parts for u in part] == [u.text for u in units]  # order kept


def test_pack_carries_overlap_between_chunks():
    units = _units("a b c.", "d e f.", "g h i.", "j k l.")
    parts = pack_units(units, "[H]", word_count, max_tokens=12, overlap_tokens=3)
    assert parts[1][0].text == parts[0][-1].text  # last sentence repeated


def test_pack_never_repeats_a_whole_chunk_as_overlap():
    units = _units("one two.", "three four.")
    parts = pack_units(units, "[H]", word_count, max_tokens=6, overlap_tokens=50)
    assert [[u.text for u in p] for p in parts] == [["one two."], ["three four."]]


def test_pack_splits_an_oversized_unit():
    long_unit = Unit(" ".join(f"w{i}" for i in range(50)), 3, "3", item_id="X-1")
    parts = pack_units([long_unit], "[H]", word_count, max_tokens=15)
    assert len(parts) > 1
    assert all(word_count(compose("[H]", p)) <= 15 for p in parts)
    assert all(u.item_id == "X-1" and u.page_pdf == 3 for p in parts for u in p)


def test_compose_marks_paragraphs():
    units = [Unit("First.", 1, "1", new_paragraph=True), Unit("Same para.", 1, "1"),
             Unit("Second.", 1, "1", new_paragraph=True)]
    assert compose("[H]", units) == "[H]\nFirst. Same para.\nSecond."


# --------------------------------------------------------------------------- table parsing (pure logic)


def _block(text: str, x0: float, x1: float, page: int = 27, y0: float = 100.0) -> Block:
    return Block(page, str(page - 5), x0, y0, x1, text)


def test_rmf_table_subcategories_attach_by_id_not_order():
    blocks = [
        _block("GOVERN 1.1: Legal requirements are understood.", 207, 516),  # before its category
        _block("GOVERN 1: Policies are in place", 96, 185),
        _block("and implemented effectively.", 96, 185),  # left-column continuation
        _block("GOVERN 1.2: Trustworthy characteristics are", 207, 516),
        _block("integrated into policies.", 207, 516, page=28),  # right-column continuation
        _block("Continued on next page", 408, 522),
        _block("Prose after the table spans the full page width.", 90, 522),
    ]
    groups, prose = parse_rmf_core_tables(blocks)
    assert len(groups) == 1
    assert groups[0].text == "GOVERN 1: Policies are in place and implemented effectively."
    assert [i.item_id for i in groups[0].items] == ["GOVERN 1.1", "GOVERN 1.2"]
    assert groups[0].items[1].text.endswith("integrated into policies.")
    assert [b.text for b in prose] == ["Prose after the table spans the full page width."]


def _row(page: int, y0: float, *cells: tuple[float, str]) -> TableRow:
    return TableRow(page, str(page), y0, tuple(cells))


def test_gai_table_rows_grouped_with_continuations():
    rows = [
        _row(18, 80, (90, "GOVERN 1.3: Processes are in place to determine")),
        _row(18, 90, (90, "the needed level of risk management.")),
        _row(18, 100, (35, "Action ID"), (92, "Suggested Action"), (432, "GAI Risks")),
        _row(18, 110, (35, "GV-1.3-001"), (92, "Consider factors when"), (432, "Information Integrity;")),
        _row(19, 72, (92, "defining risk tiers."), (432, "Confabulation")),  # page-break continuation
        _row(19, 90, (35, "GV-1.3-002"), (92, "Establish thresholds."), (432, "CBRN Information")),
        _row(19, 100, (35, "AI Actor Tasks: Governance and Oversight")),
    ]
    [group] = parse_gai_action_tables(rows)
    assert group.group_id == "GOVERN 1.3"
    assert group.text.endswith("the needed level of risk management.")
    first, second = group.items
    assert first.item_id == "GV-1.3-001"
    assert first.text == "Consider factors when defining risk tiers."
    assert first.risks == "Information Integrity; Confabulation"
    assert second.item_id == "GV-1.3-002"
    assert group.actor_tasks == "AI Actor Tasks: Governance and Oversight"


# --------------------------------------------------------------------------- the real corpus


def _table_ids(chunks, pattern: str) -> set[str]:
    regex = re.compile(pattern)
    return {i.strip() for c in chunks for i in c.ids.split(",") if regex.fullmatch(i.strip())}


def test_every_ai_rmf_category_and_subcategory_is_chunked(ingested):
    """19 categories and 72 subcategories (Govern 19, Map 18, Measure 22, Manage 13)."""
    chunks = ingested["ai_100_1"].chunks
    assert len(_table_ids(chunks, r"(GOVERN|MAP|MEASURE|MANAGE) \d+")) == 19
    subcategories = _table_ids(chunks, r"(GOVERN|MAP|MEASURE|MANAGE) \d+\.\d+")
    assert len(subcategories) == 72
    for function, count in {"GOVERN": 19, "MAP": 18, "MEASURE": 22, "MANAGE": 13}.items():
        assert sum(s.startswith(function + " ") for s in subcategories) == count


def test_every_gai_action_is_chunked_once(ingested):
    chunks = [c for c in ingested["ai_600_1"].chunks if c.chunk_type == "action_table"]
    action_ids = [i.strip() for c in chunks for i in c.ids.split(",")
                  if re.fullmatch(r"(GV|MP|MS|MG)-\d+\.\d+-\d{3}", i.strip())]
    assert len(action_ids) == 211
    assert len(set(action_ids)) == 211
    assert len(_table_ids(chunks, r"(GOVERN|MAP|MEASURE|MANAGE) \d+\.\d+")) == 49
    assert all(c.gai_risks for c in chunks)


def test_chunks_fit_the_embedding_model(ingested, embedder, settings):
    for doc in ingested.values():
        for chunk in doc.chunks:
            limit = settings.table_chunk_max_tokens if chunk.chunk_type.endswith("table") else settings.chunk_max_tokens
            assert embedder.count_tokens(chunk.text) <= min(limit, embedder.max_seq_length), chunk.chunk_id


def test_chunk_metadata_is_complete(ingested):
    all_chunks = [c for doc in ingested.values() for c in doc.chunks]
    assert len({c.chunk_id for c in all_chunks}) == len(all_chunks)
    for chunk in all_chunks:
        assert chunk.text.startswith("[")  # contextual header (D4)
        assert chunk.page_label and chunk.section_title and chunk.section_path
        assert chunk.page_pdf <= chunk.page_end_pdf
        # Chroma accepts only str/int/float/bool metadata.
        assert all(isinstance(v, (str, int)) for v in chunk.to_metadata().values())


def test_front_matter_and_references_are_not_indexed(ingested):
    assert min(c.page_pdf for c in ingested["ai_100_1"].chunks) >= 6  # cover, contents: PDF 1–5
    assert min(c.page_pdf for c in ingested["ai_600_1"].chunks) >= 5
    assert max(c.page_end_pdf for c in ingested["ai_600_1"].chunks) < 58  # references start at 58


def test_headings_are_not_repeated_as_body_text(ingested):
    for chunk in ingested["ai_100_1"].chunks:
        assert "\n5.2 Map\n" not in chunk.text


def test_chunks_jsonl_round_trip(ingested, tmp_path):
    chunks = ingested["ai_100_1"].chunks
    path = tmp_path / "chunks.jsonl"
    save_chunks(chunks, path)
    assert load_chunks(path) == chunks
