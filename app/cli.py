"""Command-line chat over the NIST AI RMF documents (decision D22).

    python -m app.cli                          interactive chat in a new thread
    python -m app.cli --thread demo            name or resume a conversation thread
    python -m app.cli --debug                  also show the graph path, queries, scores, rate limits
    python -m app.cli "question 1" "question 2"            ask in order (same thread), then exit
    python -m app.cli --save docs/transcripts/x.md "q1"    also write a Markdown transcript

In the chat: /new starts a new thread, /debug toggles the trace, /exit quits.
Conversations are stored in data/checkpoints.sqlite, so --thread resumes them after a restart.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.text import Text

from app.config import Settings, get_settings
from app.llm_factory import LLMConfigurationError, describe_llm_error, rate_limit_status


@dataclass
class Turn:
    question: str
    answer: str = ""
    sources: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    error: str = ""  # user-facing error message if the turn failed


def new_thread_id() -> str:
    return f"cli-{uuid.uuid4().hex[:8]}"


# --------------------------------------------------------------------------- running a turn


def run_turn(app, question: str, thread_id: str, debug: bool = False) -> Turn:
    """Run one question through the graph; an LLM failure becomes a clear message, not a crash."""
    from app.graph.build import ask  # heavy imports (torch, chroma) only when needed

    turn = Turn(question)
    start = time.perf_counter()
    try:
        state = ask(app, question, thread_id)
    except Exception as exc:  # noqa: BLE001 - the CLI must stay alive; details shown with --debug
        turn.error = describe_llm_error(exc)
        if debug:
            turn.error += "\n" + traceback.format_exc()
    else:
        turn.answer, turn.sources, turn.trace = state["answer"], state["sources"], state["trace"]
    turn.seconds = time.perf_counter() - start
    return turn


# --------------------------------------------------------------------------- terminal output


def rate_limit_lines() -> list[str]:
    """One line per model from the latest Groq headers (requests = per day, tokens = per minute)."""
    lines = []
    for model, h in rate_limit_status().items():
        lines.append(
            f"{model}: requests/day {h.get('x-ratelimit-remaining-requests', '?')}/{h.get('x-ratelimit-limit-requests', '?')}"
            f" · tokens/min {h.get('x-ratelimit-remaining-tokens', '?')}/{h.get('x-ratelimit-limit-tokens', '?')}"
            f" (resets in {h.get('x-ratelimit-reset-tokens', '?')})"
        )
    return lines


def print_turn(console: Console, turn: Turn, debug: bool) -> None:
    # Text objects, not markup strings: answers contain "[C1]", which rich would read as markup.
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


# --------------------------------------------------------------------------- Markdown transcript


def transcript_header(thread_id: str, settings: Settings) -> str:
    return (
        f"# Transcript: thread `{thread_id}`\n\n"
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"- Models: router `{settings.llm_router_model}` · generator `{settings.llm_generator_model}`"
        f" · fallback `{settings.llm_fallback_model}`\n"
        f"- Command: `python -m app.cli {shlex.join(sys.argv[1:])}`\n"
    )


def turn_markdown(turn: Turn, number: int, debug: bool) -> str:
    parts = [f"\n## {number}. {turn.question}\n", f"**You:** {turn.question}\n"]
    if turn.error:
        parts.append(f"**Error:** {turn.error}\n")
        return "\n".join(parts)
    parts.append(f"**Assistant:** {turn.answer}\n")
    if turn.sources:
        parts.append("**Sources:**\n")
        for source in turn.sources:
            line = f"- [{source['label']}] {source['citation']}"
            if source.get("image_path"):
                line += f" · figure image: `{source['image_path']}`"
            parts.append(line)
        parts.append("")
    if debug:
        parts.append(f"<details><summary>Graph trace ({turn.seconds:.1f} s)</summary>\n\n```text")
        parts.extend(f"{entry['node']}: {entry['detail']}" for entry in turn.trace)
        parts.append("```\n\n</details>\n")
    return "\n".join(parts)


# --------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Ask questions about the NIST AI RMF 1.0 and its Generative AI Profile.",
    )
    parser.add_argument("questions", nargs="*", help="questions to ask in order (same thread); omit to chat")
    parser.add_argument("--thread", help="conversation thread ID (default: a new one); reuse it to resume")
    parser.add_argument("--debug", action="store_true", help="show graph path, queries, scores and rate limits")
    parser.add_argument("--save", type=Path, help="write a Markdown transcript to this file")
    return parser


def chat(app, console: Console, thread_id: str, debug: bool, on_turn) -> None:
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


def main(argv: list[str] | None = None, app=None, console: Console | None = None) -> int:
    """Returns the exit code: 0 if every turn succeeded, 1 otherwise. ``app`` is injectable for tests."""
    args = build_parser().parse_args(argv)
    console = console or Console()
    settings = get_settings()
    thread_id = args.thread or new_thread_id()

    if app is None:
        from app.graph.build import create_app
        from app.retrieval.retriever import IndexOutOfSyncError
        from app.retrieval.vector_store import EmbeddingModelMismatchError

        # Setup problems get one clear message (each says which command fixes it), no traceback.
        # FileNotFoundError covers missing chunks.jsonl and missing model files.
        startup_errors = (LLMConfigurationError, FileNotFoundError, IndexOutOfSyncError, EmbeddingModelMismatchError)
        try:
            with console.status("Loading models and indexes..."):
                app = create_app(settings)
        except startup_errors as exc:
            console.print(Text(f"Cannot start: {exc}", style="bold red"))
            return 1

    console.print(Text(f"Thread: {thread_id}  (resume with --thread {thread_id})", style="dim"))
    transcript: list[str] = [transcript_header(thread_id, settings)] if args.save else []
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
        chat(app, console, thread_id, args.debug, on_turn)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("\n".join(transcript), encoding="utf-8")
        console.print(Text(f"Transcript written: {args.save}", style="dim"))
    return 1 if failures else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # NIST text has "—", "–" and curly quotes (Windows consoles)
    sys.exit(main())
