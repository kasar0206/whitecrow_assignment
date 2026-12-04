"""The one entry point: python main.py download | prepare | chat | graph."""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
import traceback
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text

from config import Settings, get_settings
from llm import describe_llm_error, rate_limit_status

# Heavy libraries (torch, chroma, pymupdf) are imported inside the commands that need them,
# so `python main.py --help` stays fast.


# =========================================================================== download / prepare / graph


def run_download(settings: Settings, force: bool) -> int:
    from data_preparation import download_documents
    from retrieval import download_models

    download_documents(settings, force)
    download_models(settings, force)
    return 0


def run_prepare(settings: Settings, console: Console) -> int:
    """Part 1 of the workflow: documents → chunks → chunks.jsonl + ChromaDB."""
    from data_preparation import prepare_all_chunks, save_chunks
    from retrieval import build_index, count_tokens, load_embedding_model

    with console.status("Loading embedding model..."):
        model = load_embedding_model(settings)
    with console.status("Parsing PDFs and making chunks..."):
        chunks = prepare_all_chunks(settings, partial(count_tokens, model))
    save_chunks(chunks, settings.chunks_path)
    with console.status(f"Embedding {len(chunks)} chunks into ChromaDB..."):
        stored = build_index(chunks, model, settings)

    types = ("text", "core_table", "action_table", "figure")
    table = Table(title="Prepared chunks")
    for column in ("Document", *types, "total"):
        table.add_column(column, justify="left" if column == "Document" else "right")
    by_doc: dict[str, Counter] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_name, Counter())[chunk.chunk_type] += 1
    for doc_name, counts in by_doc.items():
        table.add_row(doc_name, *(str(counts[t]) for t in types), str(sum(counts.values())))
    console.print(table)

    tokens = [count_tokens(model, c.text) for c in chunks]
    over_limit = sum(t > model.max_seq_length for t in tokens)
    console.print(f"Tokens per chunk: min {min(tokens)}, max {max(tokens)} "
                  f"(model limit {model.max_seq_length}; over the limit: {over_limit})")
    console.print(f"ChromaDB records: {stored} -> {settings.chroma_dir}\nChunks file: {settings.chunks_path}")
    return 1 if over_limit else 0


def run_graph() -> int:
    from rag_graph import MERMAID_PATH, mermaid_diagram

    diagram = mermaid_diagram()
    MERMAID_PATH.parent.mkdir(parents=True, exist_ok=True)
    MERMAID_PATH.write_text(diagram, encoding="utf-8")
    print(diagram)
    print(f"Written: {MERMAID_PATH}")
    return 0


# =========================================================================== chat


@dataclass
class Turn:
    question: str
    answer: str = ""
    sources: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    error: str = ""  # message for the user if the turn failed


def new_thread_id() -> str:
    return f"cli-{uuid.uuid4().hex[:8]}"


def run_turn(app, question: str, thread_id: str, debug: bool = False) -> Turn:
    """One question through the graph. An LLM failure becomes a clear message, not a crash."""
    from rag_graph import ask

    turn = Turn(question)
    start = time.perf_counter()
    try:
        state = ask(app, question, thread_id)
    except Exception as exc:  # noqa: BLE001 - the chat must keep going; details shown with --debug
        turn.error = describe_llm_error(exc) + ("\n" + traceback.format_exc() if debug else "")
    else:
        turn.answer, turn.sources, turn.trace = state["answer"], state["sources"], state["trace"]
    turn.seconds = time.perf_counter() - start
    return turn


def rate_limit_lines() -> list[str]:
    """Latest Groq quota per model (requests = per day, tokens = per minute)."""
    return [f"{model}: requests/day {h.get('x-ratelimit-remaining-requests', '?')}/{h.get('x-ratelimit-limit-requests', '?')}"
            f" · tokens/min {h.get('x-ratelimit-remaining-tokens', '?')}/{h.get('x-ratelimit-limit-tokens', '?')}"
            f" (resets in {h.get('x-ratelimit-reset-tokens', '?')})"
            for model, h in rate_limit_status().items()]


def print_turn(console: Console, turn: Turn, debug: bool) -> None:
    # Text objects, not markup: answers contain "[C1]", which rich would treat as markup.
    if turn.error:
        console.print(Text(f"Error: {turn.error}", style="bold red"))
        return
    console.print(Text("Assistant: ", style="bold green") + Text(turn.answer))
    if turn.sources:
        console.print(Text("Sources:", style="bold"))
        for source in turn.sources:
            console.print(Text(f"  [{source['label']}] {source['citation']}", style="cyan"))
            if source.get("image_path"):
                console.print(Text(f"       figure image: {source['image_path']}", style="dim"))
    if debug:
        console.print(Text(f"--- debug ({turn.seconds:.1f} s) ---", style="dim"))
        for entry in turn.trace:
            console.print(Text(f"  {entry['node']}: ", style="magenta") + Text(entry["detail"], style="dim"))
        for line in rate_limit_lines():
            console.print(Text(f"  rate limit {line}", style="dim"))
    console.print()


def transcript_header(thread_id: str, settings: Settings) -> str:
    return (f"# Transcript: thread `{thread_id}`\n\n"
            f"- Date: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"- Models: router `{settings.llm_router_model}` · generator `{settings.llm_generator_model}`"
            f" · fallback `{settings.llm_fallback_model}`\n"
            f"- Command: `python main.py {shlex.join(sys.argv[1:])}`\n")


def turn_markdown(turn: Turn, number: int, debug: bool) -> str:
    parts = [f"\n## {number}. {turn.question}\n", f"**You:** {turn.question}\n"]
    if turn.error:
        return "\n".join([*parts, f"**Error:** {turn.error}\n"])
    parts.append(f"**Assistant:** {turn.answer}\n")
    if turn.sources:
        parts.append("**Sources:**\n")
        for source in turn.sources:
            image = f" · figure image: `{source['image_path']}`" if source.get("image_path") else ""
            parts.append(f"- [{source['label']}] {source['citation']}{image}")
        parts.append("")
    if debug:
        parts.append(f"<details><summary>Graph trace ({turn.seconds:.1f} s)</summary>\n\n```text")
        parts.extend(f"{entry['node']}: {entry['detail']}" for entry in turn.trace)
        parts.append("```\n\n</details>\n")
    return "\n".join(parts)


def chat_loop(app, console: Console, thread_id: str, debug: bool, on_turn) -> None:
    console.print(Text("Ask about the NIST AI RMF. Commands: /new  /debug  /exit", style="dim"))
    while True:
        try:
            question = console.input("\n[bold]You:[/bold] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not question:
            continue
        if question in ("/exit", "/quit", "exit", "quit"):
            return
        if question == "/new":
            thread_id = new_thread_id()
            console.print(Text(f"New thread: {thread_id}", style="dim"))
            continue
        if question == "/debug":
            debug = not debug
            console.print(Text(f"Debug {'on' if debug else 'off'}", style="dim"))
            continue
        with console.status("Thinking..."):
            turn = run_turn(app, question, thread_id, debug)
        print_turn(console, turn, debug)
        on_turn(turn, debug)


def run_chat(args, settings: Settings, console: Console) -> int:
    """Returns 0 if every turn worked, 1 otherwise."""
    from rag_graph import create_app

    try:
        with console.status("Loading models and indexes..."):
            app = create_app(settings)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        console.print(Text(f"Cannot start: {exc}", style="bold red"))  # each message says how to fix it
        return 1

    thread_id = args.thread or new_thread_id()
    console.print(Text(f"Thread: {thread_id}  (resume with --thread {thread_id})", style="dim"))
    transcript = [transcript_header(thread_id, settings)] if args.save else []
    failures = 0

    def on_turn(turn: Turn, debug: bool) -> None:
        nonlocal failures
        failures += bool(turn.error)
        if args.save:
            transcript.append(turn_markdown(turn, len(transcript), debug))

    if args.questions:
        for question in args.questions:
            console.print(Text("You: ", style="bold") + Text(question))
            turn = run_turn(app, question, thread_id, args.debug)
            print_turn(console, turn, args.debug)
            on_turn(turn, args.debug)
    else:
        chat_loop(app, console, thread_id, args.debug, on_turn)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("\n".join(transcript), encoding="utf-8")
        console.print(Text(f"Transcript written: {args.save}", style="dim"))
    return 1 if failures else 0


# =========================================================================== command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python main.py",
                                     description="Agentic RAG over the NIST AI RMF 1.0 and its GenAI Profile.")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download the PDFs and the local models")
    download.add_argument("--force", action="store_true", help="download again even if present")
    commands.add_parser("prepare", help="parse, chunk, embed and store the documents")

    chat = commands.add_parser("chat", help="ask questions (interactive if none are given)")
    chat.add_argument("questions", nargs="*", help="questions to ask in order (same thread)")
    chat.add_argument("--thread", help="conversation thread ID (default: a new one); reuse it to resume")
    chat.add_argument("--debug", action="store_true", help="show graph steps, queries, scores and rate limits")
    chat.add_argument("--save", type=Path, help="write a Markdown transcript to this file")

    commands.add_parser("graph", help="write the graph diagram to docs/graph.mmd")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()
    settings = get_settings()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.command == "download":
        return run_download(settings, args.force)
    if args.command == "prepare":
        return run_prepare(settings, console)
    if args.command == "chat":
        return run_chat(args, settings, console)
    return run_graph()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # the PDFs contain "—" and curly quotes

    # Quick test: `python main.py` (no arguments) asks these questions.
    if len(sys.argv) == 1:
        questions = ["What are the four functions of the AI RMF?", "Which one is cross-cutting?"]
        sys.exit(main(["chat", *questions]))

    sys.exit(main())
