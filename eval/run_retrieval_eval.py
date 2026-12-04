"""Compare retrieval strategies on the labelled question set (decision D23).

Usage (from the project root, after `python -m app.ingest`):
    python -m eval.run_retrieval_eval

No LLM is called, so this costs nothing and is repeatable. It reports, for the
in-scope questions:
    hit@1  : the best result is relevant
    hit@5  : a relevant chunk is in the top 5 (what the LLM receives)
    MRR@10 : mean of 1 / rank of the first relevant chunk (0 if not in the top 10)
for BM25 only, dense only, RRF, RRF + reranker, and the full pipeline (+ ID lookup).

It also prints the best reranker score of in-scope vs out-of-scope questions,
which is the evidence for the relevance threshold (decision D15).
Results are written to eval/retrieval_results.md.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from app.config import get_settings
from app.ingest.models import Chunk
from app.retrieval.retriever import HybridRetriever, load_retriever

QUESTIONS_PATH = Path(__file__).with_name("questions.yaml")
RESULTS_PATH = Path(__file__).with_name("retrieval_results.md")
DEPTH = 10


@dataclass(frozen=True)
class Question:
    qid: str
    kind: str
    text: str
    rules: tuple[dict, ...]

    @property
    def in_scope(self) -> bool:
        return bool(self.rules)


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Question(q["id"], q["kind"], q["question"], tuple(q["relevant"])) for q in data["questions"]]


def _rule_matches(rule: dict, chunk: Chunk) -> bool:
    checks = {
        "doc": lambda v: chunk.doc_id == v,
        "section": lambda v: chunk.section_id == str(v),
        "ids": lambda v: v in [i.strip() for i in chunk.ids.split(",")],
        "figure": lambda v: chunk.figure_no == int(v),
        "contains": lambda v: str(v).lower() in chunk.text.lower(),
    }
    unknown = set(rule) - set(checks)
    if unknown:
        raise ValueError(f"Unknown rule keys: {unknown}")
    return all(checks[key](value) for key, value in rule.items())


def is_relevant(question: Question, chunk: Chunk) -> bool:
    return any(_rule_matches(rule, chunk) for rule in question.rules)


def first_relevant_rank(question: Question, ranked: list[Chunk]) -> int | None:
    """1-based rank of the first relevant chunk, or None."""
    return next((rank for rank, chunk in enumerate(ranked, start=1) if is_relevant(question, chunk)), None)


def summarise(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r is not None and r <= DEPTH) / n,
    }


def strategies(retriever: HybridRetriever) -> dict[str, Callable[[str], list[Chunk]]]:
    """Each strategy maps a query to its ranked chunks (best first)."""

    def by_ids(pairs: list[tuple[str, float]]) -> list[Chunk]:
        return [retriever.get_chunk(chunk_id) for chunk_id, _ in pairs]

    return {
        "BM25": lambda q: by_ids(retriever.bm25.search(q, DEPTH)),
        "Dense": lambda q: by_ids(retriever.dense.search(q, DEPTH)),
        "RRF": lambda q: [r.chunk for r in retriever.retrieve(q, DEPTH, rerank=False, use_id_lookup=False)],
        "RRF + rerank": lambda q: [r.chunk for r in retriever.retrieve(q, DEPTH, use_id_lookup=False)],
        "Full (+ ID lookup)": lambda q: [r.chunk for r in retriever.retrieve(q, DEPTH)],
    }


def main() -> None:
    console = Console()
    settings = get_settings()
    questions = load_questions()
    in_scope = [q for q in questions if q.in_scope]
    with console.status("Loading retriever..."):
        retriever = load_retriever(settings)
        retriever.retrieve("warm-up query")  # first call loads lazily initialised parts

    # 1. Strategy comparison.
    rows, per_question = [], {}
    for name, run in strategies(retriever).items():
        started = time.perf_counter()
        ranks = [first_relevant_rank(q, run(q.text)) for q in in_scope]
        ms = (time.perf_counter() - started) * 1000 / len(in_scope)
        per_question[name] = ranks
        rows.append((name, summarise(ranks), ms))

    table = Table(title=f"Retrieval quality ({len(in_scope)} in-scope questions)")
    for column in ("Strategy", "hit@1", "hit@5", "MRR@10", "ms/query"):
        table.add_column(column, justify="left" if column == "Strategy" else "right")
    for name, metrics, ms in rows:
        table.add_row(name, f"{metrics['hit@1']:.2f}", f"{metrics['hit@5']:.2f}", f"{metrics['mrr@10']:.2f}", f"{ms:.0f}")
    console.print(table)

    # 2. Per-question ranks (None = not in the top 10).
    detail = Table(title="Rank of the first relevant chunk (- = not in top 10)")
    detail.add_column("Question")
    detail.add_column("Kind")
    for name in per_question:
        detail.add_column(name, justify="right")
    for i, q in enumerate(in_scope):
        detail.add_row(q.qid, q.kind, *(str(per_question[n][i] or "-") for n in per_question))
    console.print(detail)

    # 3. Relevance-threshold evidence (D12, D15).
    out_of_scope = [q for q in questions if not q.in_scope]
    top_results = {q.qid: retriever.retrieve(q.text, use_id_lookup=False) for q in questions}
    in_scores = {q.qid: max((r.score for r in top_results[q.qid]), default=0.0) for q in in_scope}
    out_scores = {q.qid: max((r.score for r in top_results[q.qid]), default=0.0) for q in out_of_scope}
    relevant_scores = [r.score for q in in_scope for r in top_results[q.qid] if is_relevant(q, r.chunk)]
    dense_in = [retriever.dense.search(q.text, 1)[0][1] for q in in_scope]
    dense_out = [retriever.dense.search(q.text, 1)[0][1] for q in out_of_scope]
    threshold = settings.relevance_threshold

    evidence = {
        "Reranker, best score per question": (min(in_scores.values()), max(out_scores.values())),
        "Dense cosine, best score per question": (min(dense_in), max(dense_out)),
    }
    console.print("\nCan a score separate in-scope from out-of-scope questions?")
    for label, (lowest_in, highest_out) in evidence.items():
        console.print(f"  {label}: in-scope min {lowest_in:.4f} vs out-of-scope max {highest_out:.4f} "
                      f"(gap {lowest_in - highest_out:+.4f})")
    kept = sum(s >= threshold for s in relevant_scores)
    console.print(
        f"  Lowest reranker score of any relevant chunk in a top-{settings.retrieval_top_k}: {min(relevant_scores):.4f}\n"
        f"  relevance_threshold = {threshold}: keeps {kept}/{len(relevant_scores)} relevant chunks; "
        f"out-of-scope questions passing: {sum(s >= threshold for s in out_scores.values())}/{len(out_scores)}"
    )

    _write_markdown(rows, in_scope, per_question, in_scores, out_scores, threshold,
                    evidence, relevant_scores, settings)
    console.print(f"\nWritten: {RESULTS_PATH}")


def _write_markdown(rows, in_scope, per_question, in_scores, out_scores, threshold,
                    evidence, relevant_scores, settings) -> None:
    lines = [
        "# Retrieval evaluation results",
        "",
        "Generated by `python -m eval.run_retrieval_eval` (no LLM calls). "
        f"{len(in_scope)} in-scope questions, {len(out_scores)} out-of-scope questions "
        "(see `eval/questions.yaml`). Settings: "
        f"{settings.retrieval_candidates_per_retriever} candidates per retriever, "
        f"{settings.retrieval_rerank_candidates} reranked, top-{settings.retrieval_top_k} returned, "
        f"RRF k={settings.rrf_k}. Latency measured on CPU.",
        "",
        "| Strategy | hit@1 | hit@5 | MRR@10 | ms/query |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [f"| {n} | {m['hit@1']:.2f} | {m['hit@5']:.2f} | {m['mrr@10']:.2f} | {ms:.0f} |" for n, m, ms in rows]
    lines += ["", "## Rank of the first relevant chunk (- = not in top 10)", "",
              "| Question | Kind | " + " | ".join(per_question) + " |",
              "|---|---|" + "---:|" * len(per_question)]
    for i, q in enumerate(in_scope):
        lines.append(f"| {q.qid} | {q.kind} | " + " | ".join(str(per_question[n][i] or "-") for n in per_question) + " |")
    lines += ["", "## Relevance threshold evidence", "",
              "Can a score separate in-scope from out-of-scope questions?", "",
              "| Score | In-scope min | Out-of-scope max | Gap |", "|---|---:|---:|---:|"]
    lines += [f"| {label} | {lo:.4f} | {hi:.4f} | {lo - hi:+.4f} |" for label, (lo, hi) in evidence.items()]
    kept = sum(s >= threshold for s in relevant_scores)
    lines += ["",
              f"Lowest reranker score of any relevant chunk in a top-{settings.retrieval_top_k}: "
              f"{min(relevant_scores):.4f}.",
              f"Configured `relevance_threshold`: **{threshold}**: keeps {kept}/{len(relevant_scores)} "
              f"relevant chunks; out-of-scope questions passing: "
              f"{sum(s >= threshold for s in out_scores.values())}/{len(out_scores)}.",
              "", "| Question | In scope | Best reranker score |", "|---|---|---:|"]
    lines += [f"| {qid} | yes | {score:.4f} |" for qid, score in in_scores.items()]
    lines += [f"| {qid} | no | {score:.4f} |" for qid, score in out_scores.items()]
    lines.append("")
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
