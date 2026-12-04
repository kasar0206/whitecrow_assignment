"""Citation validation and formatting (decision D17).

The LLM sees each context passage under a short label ([C1], [C2], ...) and
returns the labels it used. This module checks those labels in code:
* a label that was not in the context is dropped, from the list AND from the
  answer text, so a made-up citation can never reach the user;
* sources are written from chunk metadata (document, section, printed page,
  PDF page, linked figure), never from LLM-generated text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingest.models import Chunk

_INLINE_LABEL = re.compile(r"\[(C\d+)\]")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:!?])")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
# Some models (gpt-oss) write citations with full-width brackets, e.g. 【C1】: normalise them first.
_BRACKETS = str.maketrans({"【": "[", "】": "]", "［": "[", "］": "]"})


@dataclass(frozen=True)
class CitationCheck:
    answer: str  # answer text with invalid inline labels removed
    valid_labels: list[str]  # cited labels that exist in the context, in first-use order
    dropped_labels: list[str]  # cited labels that did not exist (hallucinated)


def label_context(chunks: list[Chunk]) -> list[tuple[str, Chunk]]:
    """Assign labels C1..Cn in context order."""
    return [(f"C{i}", chunk) for i, chunk in enumerate(chunks, start=1)]


def check_citations(answer: str, cited_labels: list[str], known_labels: set[str]) -> CitationCheck:
    answer = answer.translate(_BRACKETS)
    inline = _INLINE_LABEL.findall(answer)
    cited = list(dict.fromkeys([*inline, *(label.strip("[] ") for label in cited_labels)]))
    valid = [label for label in cited if label in known_labels]
    dropped = [label for label in cited if label not in known_labels]

    cleaned = _INLINE_LABEL.sub(lambda m: m.group(0) if m.group(1) in known_labels else "", answer)
    cleaned = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE.sub(" ", cleaned).strip()
    return CitationCheck(cleaned, valid, dropped)


def format_citation(chunk: Chunk) -> str:
    """e.g. 'NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)'."""
    where = chunk.section_title
    if chunk.chunk_type == "figure":
        where += f" > Figure {chunk.figure_no}"
    elif chunk.chunk_type in ("core_table", "action_table") and chunk.ids:
        where += f" > {chunk.ids.split(',')[0].strip()}"
    if chunk.page_end_pdf != chunk.page_pdf:
        pages = f"pp. {chunk.page_label}–{chunk.page_end_label} (PDF pp. {chunk.page_pdf}–{chunk.page_end_pdf})"
    else:
        pages = f"p. {chunk.page_label} (PDF p. {chunk.page_pdf})"
    return f"{chunk.doc_name} — {where}, {pages}"


def render_answer(answer: str, sources: list[dict]) -> str:
    """Plain-text answer with a numbered Sources section (used by the CLI)."""
    if not sources:
        return answer
    lines = [answer, "", "Sources:"]
    for source in sources:
        line = f"  [{source['label']}] {source['citation']}"
        if source.get("image_path"):
            line += f"\n       figure image: {source['image_path']}"
        lines.append(line)
    return "\n".join(lines)
