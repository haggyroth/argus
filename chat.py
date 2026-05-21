"""
chat.py
-------
Conversational loop for the Argus chat agent (Phase 4).

Entry point: python main.py --chat [path]

The loop:
  1. Load agent memory and warm up the pipeline
  2. Accept user input
  3. Call Qwen — either get a text response (print + loop) or tool calls
  4. For tool calls: apply confirmation policy, execute, inject result, repeat
  5. On exit: ask Qwen to summarise the session, update memory

Confirmation policy (from CLAUDE.md):
  - Read-only tools: execute immediately
  - rename_image: always confirm
  - process_images with > CONFIRM_THRESHOLD paths: show dry-run first, confirm
  - process_images with <= CONFIRM_THRESHOLD paths: execute immediately
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Optional

from agent_memory import (
    AgentMemory,
    add_session_summary,
    apply_corrections,
    add_rejected_tags,
    format_for_prompt,
    load_memory,
    save_memory,
)
from config import CONFIRM_THRESHOLD
from pipeline import Pipeline
from tools import (
    TOOL_REQUIRES_CONFIRMATION,
    TOOL_SCHEMAS,
    dispatch,
    set_pipeline,
)
from vision_llm import LLMUnavailableError, ToolCall, VisionLLM


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_HISTORY = 40          # keep last N messages (excluding system prompt)
EXIT_COMMANDS = {"exit", "quit", "bye", "q"}

_SYSTEM_PROMPT_BASE = """\
You are Argus, a local photo library assistant running entirely on this machine.
You help organise, tag, rename, and understand a photo collection.

You have access to tools that let you scan directories, search images, process \
them with CLIP and AI vision, write tags and descriptions, find duplicates, and \
rename files. Always prefer calling a tool over guessing about the library state.

Guiding principles:
- Be concise and factual. One short paragraph is better than three long ones.
- For large operations (> {threshold} files) always run process_images with \
dry_run=true first and summarise the proposed changes before asking for confirmation.
- Tags must be lowercase, hyphenated for multi-word terms (e.g. golden-hour).
- Never fabricate file paths — use scan_library or search_images to find them.
- When the user corrects a tag, note it — you will be asked to write a session \
summary at the end.
""".format(threshold=CONFIRM_THRESHOLD)

_SESSION_END_PROMPT = """\
The session is ending. Write a brief JSON summary of what was accomplished and \
any preferences or corrections you learned. Use exactly this schema (no other text):
{
  "summary": "2-3 sentence digest of what happened this session",
  "tag_corrections": {"wrong_tag": "correct_tag"},
  "rejected_tags": ["tag_to_never_use"],
  "style_notes": "Any new style preferences learned (empty string if none)"
}
"""


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(
    memory: AgentMemory,
    library_path: Optional[Path],
    session_id: str = "",
) -> str:
    # Unique per-session nonce placed FIRST so LM Studio's KV-cache similarity
    # check finds near-zero overlap with any cached pipeline prompt (which all
    # start with "You are a photo metadata assistant...").  The <!-- --> wrapper
    # is syntactically neutral but distinctive enough to break prefix matching.
    nonce = session_id or uuid.uuid4().hex[:12]
    parts = [f"<!-- argus-chat session:{nonce} -->", _SYSTEM_PROMPT_BASE]

    if library_path:
        parts.append(f"Current library path: {library_path.resolve()}")

    mem_block = format_for_prompt(memory)
    if mem_block:
        parts.append(mem_block)

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Confirmation gate
# ---------------------------------------------------------------------------

def _count_images_in_paths(paths: list[str]) -> int:
    """
    Return the true number of images that would be processed.
    Directories are expanded; plain file paths count as 1 each.
    Mirrors the expansion logic in tools.process_images.
    """
    from pathlib import Path as _Path
    from config import SUPPORTED_EXTENSIONS
    total = 0
    for p_str in paths:
        p = _Path(p_str)
        if p.is_dir():
            total += sum(
                1 for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        else:
            total += 1
    return total


def _needs_confirmation(tool_call: ToolCall) -> bool:
    """
    Return True if this tool call requires explicit user approval before running.
    """
    if tool_call.name == "rename_image":
        return True
    if tool_call.name == "process_images":
        dry_run = tool_call.arguments.get("dry_run", True)
        if dry_run:
            return False
        # Expand directories to get the real image count before deciding
        paths = tool_call.arguments.get("paths", [])
        return _count_images_in_paths(paths) > CONFIRM_THRESHOLD
    return False


def _ask_confirmation(prompt: str) -> bool:
    """Print prompt and return True if user types 'yes' / 'y'."""
    print(f"\n{prompt}")
    answer = input("  Proceed? [yes/no] > ").strip().lower()
    return answer in ("yes", "y")


# ---------------------------------------------------------------------------
# Message history trimmer
# ---------------------------------------------------------------------------

def _trim_history(messages: list[dict]) -> list[dict]:
    """
    Keep the system prompt plus the last MAX_HISTORY non-system messages.
    Tool result messages (role=tool) are always kept if their preceding
    assistant message is also kept — we drop from the oldest pairs.
    """
    if len(messages) <= MAX_HISTORY + 1:
        return messages
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return system + rest[-MAX_HISTORY:]


# ---------------------------------------------------------------------------
# Session-end memory update
# ---------------------------------------------------------------------------

def _end_session(llm: VisionLLM, messages: list[dict], memory: AgentMemory) -> None:
    """
    Ask Qwen to summarise the session, then update and persist memory.
    Silently skips if LM Studio is unreachable at session end.
    """
    print("\n[Saving session summary…]")
    try:
        end_messages = list(messages) + [
            {"role": "user", "content": _SESSION_END_PROMPT}
        ]
        text, _ = llm.chat(end_messages)  # no tools — just text response
        reasoning, clean = _strip_think(text or "")
        parsed = _parse_json(clean)
    except (LLMUnavailableError, Exception):
        parsed = None

    if parsed and isinstance(parsed, dict):
        summary = parsed.get("summary", "")
        corrections = parsed.get("tag_corrections") or {}
        rejected = parsed.get("rejected_tags") or []
        style = parsed.get("style_notes", "")

        if summary:
            add_session_summary(memory, summary)
        if corrections:
            apply_corrections(memory, corrections)
        if rejected:
            add_rejected_tags(memory, rejected)
        if style:
            memory.style_notes = style if not memory.style_notes else (
                memory.style_notes + " " + style
            )
    else:
        # LLM unavailable or parse failed — record a placeholder
        add_session_summary(memory, "Session ended (summary unavailable).")

    save_memory(memory)
    print("[Memory updated.]")


# ---------------------------------------------------------------------------
# Inner agentic loop
# ---------------------------------------------------------------------------

def _run_agentic_turn(
    llm: VisionLLM,
    messages: list[dict],
) -> list[dict]:
    """
    Run one complete agentic turn: call the LLM, handle any tool calls,
    and return the updated messages list with all results appended.

    Loops internally until the LLM produces a plain-text response.
    """
    while True:
        text, tool_calls = llm.chat(messages, tools=TOOL_SCHEMAS)

        if not tool_calls:
            # The tool-calling path in llm.chat() is non-streaming, so we
            # must print the response text ourselves here.
            if text:
                print(text)
            messages.append({"role": "assistant", "content": text or ""})
            return messages

        # Intercept the synthetic "reply" tool — the model uses this to signal
        # a plain-text response when schema enforcement is active.
        if len(tool_calls) == 1 and tool_calls[0].name == "reply":
            reply_text = (
                tool_calls[0].arguments.get("text")
                or tool_calls[0].arguments.get("message")
                or ""
            )
            if reply_text:
                print(reply_text)
            messages.append({"role": "assistant", "content": reply_text})
            return messages

        # Build the assistant message that carries the tool_calls
        assistant_msg: dict = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_msg)

        # Execute each tool call
        for tc in tool_calls:
            print(f"\n[tool] {tc.name}({_format_args(tc.arguments)})")

            if _needs_confirmation(tc):
                confirmed = _ask_confirmation(
                    f"  This will {_describe_action(tc)}."
                )
                if not confirmed:
                    result_str = json.dumps({"cancelled": True, "reason": "User declined."})
                    print("  → Cancelled.")
                else:
                    result_str = dispatch(tc.name, tc.arguments)
                    _print_tool_result(result_str)
            else:
                result_str = dispatch(tc.name, tc.arguments)
                _print_tool_result(result_str)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _format_args(args: dict) -> str:
    """Compact one-line representation of tool arguments for the console."""
    parts = []
    for k, v in args.items():
        if isinstance(v, list) and len(v) > 3:
            parts.append(f"{k}=[{v[0]!r}, … ({len(v)} items)]")
        else:
            parts.append(f"{k}={v!r}")
    return ", ".join(parts)


def _describe_action(tc: ToolCall) -> str:
    if tc.name == "rename_image":
        return f"rename {Path(tc.arguments.get('path','')).name} → {tc.arguments.get('new_name','')}"
    if tc.name == "process_images":
        n = len(tc.arguments.get("paths", []))
        return f"process {n} image(s) (write tags + rename)"
    return f"run {tc.name}"


def _print_tool_result(result_str: str) -> None:
    """Print a compact summary of a tool result."""
    try:
        r = json.loads(result_str)
        if "error" in r:
            print(f"  → Error: {r['error']}")
        elif "total" in r:
            print(f"  → {r['total']} image(s) found.")
        elif "results" in r:
            print(f"  → Processed {r.get('processed', '?')} image(s), {r.get('errors', 0)} error(s).")
        elif "new_path" in r:
            print(f"  → Renamed to {Path(r['new_path']).name}")
        elif "final_tags" in r:
            print(f"  → Tags written: {r.get('added_tags', [])}")
        else:
            print(f"  → Done.")
    except Exception:
        print(f"  → Done.")


def _strip_think(text: str) -> tuple[str | None, str]:
    import re
    match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if match:
        return match.group(1).strip(), (text[:match.start()] + text[match.end():]).strip()
    return None, text.strip()


def _parse_json(text: str):
    import re
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(library_path: Optional[Path] = None) -> None:
    """
    Start the interactive chat session.

    Warms up the pipeline (loads CLIP), loads memory, then enters the
    input loop. On exit, saves a session summary to memory.
    """
    # Ensure stdout can handle unicode from the LLM
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("Argus chat — type 'exit' to quit.\n")

    # Load memory
    memory = load_memory()

    # Warm up pipeline and share it with tools.py
    print("Loading CLIP model…")
    pipeline = Pipeline(dry_run=False)
    pipeline.warm_up()
    set_pipeline(pipeline)
    print("Ready.\n")

    # Check LM Studio
    llm = VisionLLM()
    if not llm.health_check():
        print(
            "WARNING: LM Studio is not reachable. "
            "Start LM Studio and load the model before continuing.",
            file=sys.stderr,
        )

    # Build initial messages
    system_content = _build_system_prompt(memory, library_path)
    messages: list[dict] = [{"role": "system", "content": system_content}]

    # Greet
    if library_path:
        print(f"Library: {library_path.resolve()}\n")

    try:
        while True:
            try:
                user_input = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue

            if user_input.lower() in EXIT_COMMANDS:
                break

            messages.append({"role": "user", "content": user_input})
            messages = _trim_history(messages)

            try:
                messages = _run_agentic_turn(llm, messages)
            except LLMUnavailableError as exc:
                print(f"\n[LM Studio unreachable: {exc}]")
                print("Check that LM Studio is running with the server enabled.")
            except Exception as exc:
                print(f"\n[Error: {exc}]")

    finally:
        _end_session(llm, messages, memory)

    print("\nGoodbye.")
