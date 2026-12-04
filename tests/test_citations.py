"""Citation validation and formatting (decision D17).

Run:  pytest tests/test_citations.py -v
"""

from __future__ import annotations

import re

import pytest

from app.citations import check_citations, format_citation, label_context, render_answer
from app.ingest.index import load_chunks
from app.ingest.models import Chunk

KNOWN = {"C1", "C2", "C3"}


def make_chunk(**overrides) -> Chunk:
    fields = dict(
        chunk_id="ai_100_1-p25-c01", doc_id="ai_100_1", doc_name="NIST AI RMF 1.0 (NIST AI 100-1)",
        chunk_type="text", section_id="s5", section_title="5. AI RMF Core", section_path="5. AI RMF Core",
        page_pdf=25, page_label="20", page_end_pdf=25, page_end_label="20", text="...",
    )
    return Chunk(**(fields | overrides))


# --------------------------------------------------------------------------- check_citations


def test_valid_citations_are_kept_unchanged():
    check = check_citations("GOVERN is cross-cutting [C1]. MAP sets context [C2].", ["C1", "C2"], KNOWN)
    assert check.answer == "GOVERN is cross-cutting [C1]. MAP sets context [C2]."
    assert check.valid_labels == ["C1", "C2"] and check.dropped_labels == []


def test_made_up_citation_is_dropped_from_text_and_list():
    check = check_citations("GOVERN is cross-cutting [C1][C9]. It applies to all stages [C7].",
                            ["C1", "C9", "C7"], KNOWN)
    assert check.answer == "GOVERN is cross-cutting [C1]. It applies to all stages."
    assert check.valid_labels == ["C1"]
    assert check.dropped_labels == ["C9", "C7"]


def test_inline_and_listed_labels_are_merged_in_first_use_order():
    check = check_citations("A [C2]. B [C1].", ["C3", "C1"], KNOWN)
    assert check.valid_labels == ["C2", "C1", "C3"]  # inline first, then listed-only


def test_listed_labels_may_carry_brackets():
    assert check_citations("A.", ["[C2]", " C1 "], KNOWN).valid_labels == ["C2", "C1"]


def test_full_width_brackets_are_normalised():
    check = check_citations("A【C1】 and B［C2］ and C【C8】.", [], KNOWN)
    assert check.answer == "A[C1] and B[C2] and C."
    assert check.valid_labels == ["C1", "C2"] and check.dropped_labels == ["C8"]


def test_answer_without_citations():
    check = check_citations("The documents do not cover this.", [], KNOWN)
    assert check.answer == "The documents do not cover this."
    assert check.valid_labels == [] and check.dropped_labels == []


def test_no_context_means_every_citation_is_dropped():
    check = check_citations("Claim [C1].", ["C1"], set())
    assert check.answer == "Claim." and check.valid_labels == [] and check.dropped_labels == ["C1"]


def test_label_context_numbers_in_order():
    a, b = make_chunk(chunk_id="a"), make_chunk(chunk_id="b")
    assert label_context([a, b]) == [("C1", a), ("C2", b)]
    assert label_context([]) == []


# --------------------------------------------------------------------------- format_citation


def test_single_page_text_chunk():
    assert format_citation(make_chunk()) == "NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core, p. 20 (PDF p. 25)"


def test_page_range():
    chunk = make_chunk(page_end_pdf=26, page_end_label="21")
    assert format_citation(chunk).endswith("5. AI RMF Core, pp. 20–21 (PDF pp. 25–26)")


def test_figure_chunk_names_the_figure():
    chunk = make_chunk(chunk_type="figure", figure_no=5, image_path="data/figures/ai_100_1-fig5.png")
    assert "5. AI RMF Core > Figure 5, p. 20" in format_citation(chunk)


@pytest.mark.parametrize("chunk_type", ["core_table", "action_table"])
def test_table_chunk_names_its_first_id(chunk_type):
    chunk = make_chunk(chunk_type=chunk_type, section_title="5.1 Govern", ids="GOVERN 1.1, GV-1.1-001")
    assert "5.1 Govern > GOVERN 1.1, p. 20" in format_citation(chunk)


def test_text_chunk_ids_are_not_added():
    assert ">" not in format_citation(make_chunk(ids="GOVERN 1.1"))


def test_every_real_chunk_formats_completely(settings):
    """All indexed chunks produce a full citation: document, section, printed and PDF page."""
    pattern = re.compile(r"^NIST .+ — .+, pp?\. \S+ \(PDF pp?\. \d+(–\d+)?\)$")
    chunks = load_chunks(settings.chunks_path)
    assert chunks
    bad = [c.chunk_id for c in chunks if not pattern.match(format_citation(c))]
    assert bad == []
    figures = [c for c in chunks if c.chunk_type == "figure"]
    assert figures and all(f"Figure {c.figure_no}" in format_citation(c) for c in figures)


# --------------------------------------------------------------------------- render_answer


def test_render_answer_lists_sources_and_figure_paths():
    sources = [
        {"label": "C1", "chunk_id": "x", "citation": "Doc — 5. AI RMF Core, p. 20 (PDF p. 25)", "image_path": ""},
        {"label": "C2", "chunk_id": "y", "citation": "Doc — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)",
         "image_path": "data/figures/ai_100_1-fig5.png"},
    ]
    text = render_answer("Answer [C1][C2].", sources)
    assert text.splitlines() == [
        "Answer [C1][C2].",
        "",
        "Sources:",
        "  [C1] Doc — 5. AI RMF Core, p. 20 (PDF p. 25)",
        "  [C2] Doc — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)",
        "       figure image: data/figures/ai_100_1-fig5.png",
    ]


def test_render_answer_without_sources_is_just_the_answer():
    assert render_answer("No information found.", []) == "No information found."
