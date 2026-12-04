"""Prompts and message builders.

Kept apart from the nodes so they can be read and changed in one place, and so
tests can check exactly what the LLM receives.
"""

from __future__ import annotations

import base64
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.config import PROJECT_ROOT
from app.ingest.models import Chunk

KNOWLEDGE_BASE = (
    "NIST AI RMF 1.0 (NIST AI 100-1, the AI Risk Management Framework) and the "
    "NIST AI RMF Generative AI Profile (NIST AI 600-1)"
)

# --------------------------------------------------------------------------- canned replies (no LLM call)

SMALLTALK_REPLY = (
    "I'm here to help with questions about the " + KNOWLEDGE_BASE + ", answered with sources. "
    "For example: \"What are the four core functions of the AI RMF?\" or "
    "\"What is confabulation in generative AI?\""
)

DECLINE_REPLY = (
    "That question is outside what I can answer. I only answer questions about the "
    + KNOWLEDGE_BASE + ", and only from those documents."
)

# --------------------------------------------------------------------------- contextualize + route

ROUTER_SYSTEM = f"""You are the first step of a question-answering assistant whose knowledge base is: {KNOWLEDGE_BASE}.

Do two things for the user's latest message:

1. standalone_question: rewrite it as a self-contained question, using the conversation so far to resolve references such as "it", "that one", "which one", "the second", "those". Keep the user's intent and wording; do not answer it. If it is already self-contained, return it unchanged.

2. route:
- "rag": the question is about AI risk management, the NIST AI RMF or its Generative AI Profile, trustworthy or responsible AI, AI governance, AI risks or harms, AI actors, or anything these documents could plausibly cover. When unsure, choose "rag".
- "smalltalk": greetings, thanks, or questions about what this assistant can do.
- "out_of_scope": clearly unrelated to AI risk management (e.g. cooking, sports, general trivia, coding help)."""


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def build_router_messages(
    history: list[BaseMessage], question: str, history_turns: int, max_chars: int
) -> list[BaseMessage]:
    """System prompt + the last ``history_turns`` turns (truncated) + the new question."""
    recent = [m for m in history if isinstance(m, (HumanMessage, AIMessage))][-2 * history_turns:]
    lines = []
    for message in recent:
        speaker = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{speaker}: {_truncate(str(message.content), max_chars)}")
    conversation = "\n".join(lines) if lines else "(no earlier messages)"
    return [
        SystemMessage(ROUTER_SYSTEM),
        HumanMessage(f"Conversation so far:\n{conversation}\n\nLatest user message:\n{question}"),
    ]


# --------------------------------------------------------------------------- query rewrite

REWRITE_SYSTEM = f"""You improve search queries for a search engine over: {KNOWLEDGE_BASE}.
The previous queries did not find relevant passages. Write ONE new query for the same question that is more likely to match the documents' wording: use NIST terminology (e.g. "trustworthy AI characteristics", "AI actors", "GAI risks", "suggested actions"), expand abbreviations, and add likely synonyms. It must differ from the previous queries. Return only the query."""


def build_rewrite_messages(question: str, previous_queries: list[str]) -> list[BaseMessage]:
    tried = "\n".join(f"- {q}" for q in previous_queries)
    return [
        SystemMessage(REWRITE_SYSTEM),
        HumanMessage(f"Question: {question}\n\nQueries already tried:\n{tried}"),
    ]


# --------------------------------------------------------------------------- answer generation

GENERATE_SYSTEM = f"""You answer questions about {KNOWLEDGE_BASE}.

Rules:
- Use ONLY the numbered context passages below. Do not use outside knowledge, even if you know the answer.
- After each statement, cite the passage(s) it comes from with their labels in plain ASCII square brackets, e.g. [C1] or [C2][C3].
- In "cited_ids", list every label you cited, e.g. ["C1", "C3"].
- If the passages only partly answer the question, answer that part and say clearly what the documents do not cover.
- If the passages do not answer the question at all, say so in one sentence and return an empty "cited_ids".
- Be concise and precise: prefer the documents' own terms; use a short list when the answer has several items."""

VISION_NOTE = (
    "\n- Images of some cited figures are attached. Use them only to support what the "
    "figure's context passage says, and cite that passage's label."
)


def context_block(labelled: list[tuple[str, Chunk]]) -> str:
    """Context passages, each with its label and printed page."""
    return "\n\n".join(f"[{label}] (page {chunk.page_label})\n{chunk.text}" for label, chunk in labelled)


def _image_part(path: Path) -> dict:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def figure_images(labelled: list[tuple[str, Chunk]], max_images: int) -> list[Path]:
    """Existing image files of figure chunks in the context, in context order (D6)."""
    paths: list[Path] = []
    for _, chunk in labelled:
        if chunk.chunk_type == "figure" and chunk.image_path:
            path = Path(chunk.image_path)
            path = path if path.is_absolute() else PROJECT_ROOT / path
            if path.is_file():
                paths.append(path)
    return paths[:max_images]


def build_generation_messages(
    question: str, labelled: list[tuple[str, Chunk]], images: list[Path]
) -> list[BaseMessage]:
    """System rules + context + question; figure images attached as image parts if given."""
    system = GENERATE_SYSTEM + (VISION_NOTE if images else "")
    text = f"Context passages:\n\n{context_block(labelled)}\n\nQuestion: {question}"
    if not images:
        return [SystemMessage(system), HumanMessage(text)]
    parts: list = [{"type": "text", "text": text}] + [_image_part(p) for p in images]
    return [SystemMessage(system), HumanMessage(content=parts)]
