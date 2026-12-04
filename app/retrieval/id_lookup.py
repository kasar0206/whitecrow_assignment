"""Exact-ID lookup (decision D13).

Questions such as "What does GV-1.3-004 recommend?" or "Explain MAP 1.5" name
the exact entry they want. Each table chunk lists the IDs it contains in its
``ids`` metadata, so the right chunk can be fetched directly: no ranking needed.
"""

from __future__ import annotations

import re

from app.ingest.models import Chunk

# GenAI action IDs: GV-1.3-004, MP-2.3-001, MS-..., MG-...
_ACTION_ID = re.compile(r"\b(GV|MP|MS|MG)-(\d+\.\d+-\d{3})\b", re.IGNORECASE)
# AI RMF categories / subcategories: "GOVERN 1", "MAP 1.5" (any case).
_RMF_ID = re.compile(r"\b(GOVERN|MAP|MEASURE|MANAGE)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)


def extract_ids(query: str) -> list[str]:
    """IDs mentioned in the query, normalised to the documents' form, in order."""
    found: list[tuple[int, str]] = []
    for match in _ACTION_ID.finditer(query):
        found.append((match.start(), f"{match.group(1).upper()}-{match.group(2)}"))
    for match in _RMF_ID.finditer(query):
        found.append((match.start(), f"{match.group(1).upper()} {match.group(2)}"))
    return list(dict.fromkeys(item_id for _, item_id in sorted(found)))


class IdIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._by_id: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            for item_id in chunk.ids.split(","):
                if item_id.strip():
                    self._by_id.setdefault(item_id.strip(), []).append(chunk)

    def lookup(self, ids: list[str]) -> list[Chunk]:
        """Chunks containing any of ``ids`` (each chunk once, in the order of ``ids``)."""
        seen: dict[str, Chunk] = {}
        for item_id in ids:
            for chunk in self._by_id.get(item_id, []):
                seen.setdefault(chunk.chunk_id, chunk)
        return list(seen.values())
