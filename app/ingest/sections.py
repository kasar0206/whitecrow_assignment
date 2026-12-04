"""Section detection (decision D3): PDF bookmarks, corrected against the page text.

The bookmarks give reliable section *titles* and nesting, but not always reliable
*pages* (e.g. all four AI RMF appendices point to PDF page 38; they really start
on 40, 43, 45 and 47). So each title is located in the text itself: the first
fully bold visual row, after the previous heading, whose text equals the title
once the section number is removed.

Exact whole-row matching avoids two traps measured on these PDFs:
* the contents page lists every title, but each row ends with a page number;
* bold words inside sentences (e.g. "GOVERN ... MAP") are not a whole row.
"""

from __future__ import annotations

import bisect
import logging
import re

from app.ingest.clean import normalize_key, normalize_text
from app.ingest.models import BoldRow, ParsedDocument, Section

logger = logging.getLogger(__name__)

# "5.2 ", "1. ", "2.10. ", "A.1.3. "
_SECTION_NUMBER = re.compile(r"^((?:[A-Z]\.)?\d+(?:\.\d+)*)\.?\s+")
_APPENDIX = re.compile(r"^(Appendix [A-Z])[.:]")
_MAX_TITLE_CONTINUATION_GAP = 40.0  # points between a title's first and second row


def _strip_number(key: str) -> str:
    return _SECTION_NUMBER.sub("", key, count=1)


def _section_id(heading_text: str) -> str:
    match = _SECTION_NUMBER.match(heading_text)
    if match:
        return match.group(1)
    match = _APPENDIX.match(heading_text)
    return match.group(1) if match else ""


def _match_heading(rows: list[BoldRow], index: int, target: str) -> str | None:
    """Return the heading text if ``rows[index]`` (or it + the next row) is ``target``."""
    row = rows[index]
    if _strip_number(normalize_key(row.text)) == target:
        return row.text
    if index + 1 < len(rows):
        nxt = rows[index + 1]
        if nxt.page_pdf == row.page_pdf and 0 < nxt.y0 - row.y0 <= _MAX_TITLE_CONTINUATION_GAP:
            combined = normalize_text(f"{row.text} {nxt.text}")
            if _strip_number(normalize_key(combined)) == target:
                return combined
    return None


def locate_sections(parsed: ParsedDocument) -> list[Section]:
    rows = sorted(parsed.bold_rows, key=lambda r: (r.page_pdf, r.y0))
    skip_titles = {normalize_key(title) for title in parsed.doc.skip_sections}
    sections: list[Section] = []
    breadcrumb: list[tuple[int, str]] = []  # (bookmark level, label)
    start = 0  # headings appear in bookmark order: search forward only

    for level, title, _bookmark_page in parsed.toc:
        title = normalize_text(title)
        if not re.search(r"[A-Za-z]", title):
            continue  # junk bookmarks such as "1." in the GenAI Profile
        target = _strip_number(title.lower())

        found = next(
            (
                (i, heading)
                for i in range(start, len(rows))
                if (heading := _match_heading(rows, i, target)) is not None
            ),
            None,
        )
        if found is None:
            logger.warning("%s: heading %r not found in the text", parsed.doc.doc_id, title)
            continue

        index, heading = found
        row = rows[index]
        breadcrumb = [item for item in breadcrumb if item[0] < level] + [(level, heading)]
        sections.append(
            Section(
                section_id=_section_id(heading),
                label=heading,
                path=" > ".join(label for _, label in breadcrumb),
                page_pdf=row.page_pdf,
                y0=row.y0,
                skip=normalize_key(title) in skip_titles,
            )
        )
        start = index + 1

    return sections


class SectionIndex:
    """Finds the section that contains a given position (page, y)."""

    def __init__(self, sections: list[Section]) -> None:
        self._sections = sorted(sections, key=lambda s: (s.page_pdf, s.y0))
        self._keys = [(s.page_pdf, s.y0) for s in self._sections]

    def at(self, page_pdf: int, y0: float) -> Section | None:
        """The last section starting at or before (page, y); None for front matter."""
        index = bisect.bisect_right(self._keys, (page_pdf, y0 + 0.5)) - 1
        return self._sections[index] if index >= 0 else None

    def is_heading(self, text: str) -> bool:
        key = normalize_key(text)
        return any(key == normalize_key(s.label) for s in self._sections)
