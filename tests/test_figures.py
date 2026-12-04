"""Linked figure store (decision D5): caption chunk <-> saved image.

Run:  pytest tests/test_figures.py -v
"""

from __future__ import annotations

from pathlib import Path

from app.config import PROJECT_ROOT

# Figure number -> PDF page (checked against the AI RMF "List of Figures").
EXPECTED_FIGURE_PAGES = {1: 10, 2: 15, 3: 16, 4: 17, 5: 25}


def _resolve(image_path: str) -> Path:
    path = Path(image_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def test_each_ai_rmf_figure_has_one_caption_and_one_image(ingested):
    figures = ingested["ai_100_1"].parsed.figures
    assert {f.figure_no: f.page_pdf for f in figures} == EXPECTED_FIGURE_PAGES
    assert len(figures) == len(EXPECTED_FIGURE_PAGES)  # no duplicates
    for figure in figures:
        assert figure.caption.startswith(f"Fig. {figure.figure_no}.")
        image = _resolve(figure.image_path)
        assert image.is_file(), figure.image_path
        assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert image.stat().st_size > 10_000


def test_figure_chunks_link_caption_and_image(ingested):
    chunks = {c.figure_no: c for c in ingested["ai_100_1"].chunks if c.chunk_type == "figure"}
    assert set(chunks) == set(EXPECTED_FIGURE_PAGES)
    fig5 = chunks[5]
    assert "cross-cutting" in fig5.text  # the answer to the brief's follow-up example
    assert fig5.page_label == "20"
    assert fig5.section_path == "5. AI RMF Core"
    assert fig5.image_path.endswith("ai_100_1-fig5.png")


def test_genai_profile_has_no_figures(ingested):
    assert ingested["ai_600_1"].parsed.figures == []
