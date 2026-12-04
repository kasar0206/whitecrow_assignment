"""Parsing, text cleanup and section detection (decisions D1–D3, D7, D8).

Expected values were checked by hand against the PDFs.

Run:  pytest tests/test_parse.py -v
"""

from __future__ import annotations

import re

import pytest

from app.ingest.clean import normalize_text


# --------------------------------------------------------------------------- cleanup (D7)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Human-AI Conﬁguration", "Human-AI Configuration"),  # ligature "ﬁ"
        ("orga-\nnizational", "organizational"),  # justification hyphen removed
        ("Human-\nAI", "Human-AI"),  # real hyphen kept
        ("GV-\n1.1-001", "GV-1.1-001"),  # IDs stay intact
        ("  many \n\n spaces\tand lines ", "many spaces and lines"),
        ("soft­hyphen", "softhyphen"),
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


# --------------------------------------------------------------------------- page furniture and labels (D8)


def test_running_headers_and_page_numbers_are_removed(ingested):
    """Checked on content pages: the cover pages show the title "NIST AI 100-1"
    as real text (not a running header), and front matter is never indexed."""
    furniture = re.compile(r"^(NIST AI \d+-\d+|AI RMF 1\.0|Page \w+|\d+)$")
    for doc in ingested.values():
        first_content_page = min(s.page_pdf for s in doc.sections)
        content_blocks = [b for b in doc.parsed.blocks if b.page_pdf >= first_content_page]
        assert not [b.text for b in content_blocks if furniture.match(b.text)]


@pytest.mark.parametrize(
    ("doc_id", "page_pdf", "printed"),
    [("ai_100_1", 25, "20"), ("ai_100_1", 40, "35"), ("ai_600_1", 17, "13"), ("ai_600_1", 51, "47")],
)
def test_printed_page_numbers(ingested, doc_id, page_pdf, printed):
    labels = {b.page_label for b in ingested[doc_id].parsed.blocks if b.page_pdf == page_pdf}
    labels |= {r.page_label for r in ingested[doc_id].parsed.rows if r.page_pdf == page_pdf}
    assert labels == {printed}


def test_gai_footnotes_near_page_bottom_are_kept(ingested):
    """Footnotes sit just above the GenAI page number; position alone must not drop them."""
    texts = " ".join(b.text for b in ingested["ai_600_1"].parsed.blocks if b.page_pdf == 17)
    assert "AI Actors are defined by the OECD" in texts


# --------------------------------------------------------------------------- sections (D3)


def test_all_ai_rmf_sections_found_with_corrected_pages(ingested):
    sections = {s.label: s for s in ingested["ai_100_1"].sections}
    assert len(sections) == 30
    # Bookmarks point every appendix to PDF page 38; the text says otherwise.
    assert sections["Appendix A: Descriptions of AI Actor Tasks from Figures 2 and 3"].page_pdf == 40
    assert sections["Appendix B: How AI Risks Differ from Traditional Software Risks"].page_pdf == 43
    assert sections["Appendix C: AI Risk Management and Human-AI Interaction"].page_pdf == 45
    assert sections["Appendix D: Attributes of the AI RMF"].page_pdf == 47
    # Must not match the contents page (PDF 4), which lists every title.
    assert sections["Executive Summary"].page_pdf == 6


def test_section_ids_and_paths(ingested):
    by_id = {s.section_id: s for s in ingested["ai_100_1"].sections if s.section_id}
    assert by_id["5.2"].path == "5. AI RMF Core > 5.2 Map"
    assert by_id["1.2.1"].path == (
        "1. Framing Risk > 1.2 Challenges for AI Risk Management > 1.2.1 Risk Measurement"
    )


def test_all_gai_sections_found_and_references_skipped(ingested):
    sections = ingested["ai_600_1"].sections
    assert len(sections) == 26  # 28 bookmarks minus 2 junk entries ("1.", "2.")
    by_id = {s.section_id: s for s in sections}
    assert by_id["2.10"].label == "2.10. Intellectual Property"
    assert by_id["3"].page_pdf == 16
    skipped = [s.label for s in sections if s.skip]
    assert skipped == ["Appendix B. References"]


def test_gai_subcategory_header_outside_table_box_is_captured(ingested):
    """'GOVERN 1.1: ...' only overlaps the table edge, so it is read as a text line."""
    rows = [r for r in ingested["ai_600_1"].parsed.rows if r.page_pdf == 17]
    assert any(r.cells[0][1].startswith("GOVERN 1.1:") for r in rows)
    assert any(r.cells[0][1].startswith("AI Actor Tasks:") for r in rows)
