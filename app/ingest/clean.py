"""Text cleanup (decision D7).

Applied to every extracted block and table cell, so keyword search (BM25)
matches clean words and the LLM sees readable text.
"""

from __future__ import annotations

import re
import unicodedata

# "orga-\nnizational" -> "organizational": the hyphen only exists because of justification.
_HYPHEN_BREAK_LOWER = re.compile(r"([a-z])-\n([a-z])")
# Any other hyphen at a line end is a real hyphen: "Human-\nAI" -> "Human-AI", "GV-\n1.1" -> "GV-1.1".
_HYPHEN_BREAK_OTHER = re.compile(r"-\n")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Return ``text`` as one clean line.

    * NFKC folds ligatures (e.g. U+FB01 "ﬁ" -> "fi") and compatibility characters.
    * Line-break hyphenation is undone between lowercase letters.
    * All whitespace runs (including newlines) become a single space.

    Known trade-off: a genuine hyphenated word broken across lines
    ("socio-\\ntechnical") loses its hyphen.
    """
    text = unicodedata.normalize("NFKC", text).replace("­", "")
    text = _HYPHEN_BREAK_LOWER.sub(r"\1\2", text)
    text = _HYPHEN_BREAK_OTHER.sub("-", text)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_key(text: str) -> str:
    """Comparison key for heading matching: normalised, lower-case."""
    return normalize_text(text).lower()
