"""
agent_memory.py
---------------
Persistent agent memory stored in ~/.argus/memory.yaml.

Memory survives across sessions and is injected into Qwen's system prompt
so the agent adapts over time without a database. Three types of content:

  tag_corrections  — user-confirmed substitutions ("abstract" → "geometric-pattern")
  rejected_tags    — terms to never suggest for this library
  style_notes      — free-form preferences Qwen writes to itself
  session_summaries — last MAX_SUMMARIES session digests for continuity
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from config import AGENT_MEMORY_PATH


MAX_SUMMARIES = 5


# ---------------------------------------------------------------------------
# Memory dataclass
# ---------------------------------------------------------------------------

@dataclass
class AgentMemory:
    tag_corrections: dict[str, str] = field(default_factory=dict)
    rejected_tags: list[str] = field(default_factory=list)
    style_notes: str = ""
    session_summaries: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Load / Save
# ---------------------------------------------------------------------------

def load_memory(path: Optional[Path] = None) -> AgentMemory:
    """
    Load agent memory from disk.

    Returns a blank AgentMemory if the file does not exist yet —
    first-run behaviour is intentionally a no-op.
    """
    p = Path(path or AGENT_MEMORY_PATH)
    if not p.exists():
        return AgentMemory()

    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return AgentMemory(
        tag_corrections=dict(raw.get("tag_corrections") or {}),
        rejected_tags=list(raw.get("rejected_tags") or []),
        style_notes=str(raw.get("style_notes") or ""),
        session_summaries=list(raw.get("session_summaries") or []),
    )


def save_memory(memory: AgentMemory, path: Optional[Path] = None) -> None:
    """
    Write agent memory to disk, creating parent directories as needed.

    Trims session_summaries to the last MAX_SUMMARIES entries before saving
    so the file stays small.
    """
    p = Path(path or AGENT_MEMORY_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "tag_corrections": memory.tag_corrections,
        "rejected_tags": memory.rejected_tags,
        "style_notes": memory.style_notes,
        "session_summaries": memory.session_summaries[-MAX_SUMMARIES:],
    }

    with p.open("w", encoding="utf-8") as fh:
        yaml.dump(data, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def format_for_prompt(memory: AgentMemory) -> str:
    """
    Render memory as a concise block for injection into the system prompt.

    Returns an empty string if all memory fields are blank — avoids adding
    a noisy empty section to the prompt on first run.
    """
    sections: list[str] = []

    if memory.tag_corrections:
        pairs = ", ".join(f'"{k}" → "{v}"' for k, v in memory.tag_corrections.items())
        sections.append(f"Tag corrections learned from user: {pairs}.")

    if memory.rejected_tags:
        tags = ", ".join(f'"{t}"' for t in memory.rejected_tags)
        sections.append(f"Tags to never suggest: {tags}.")

    if memory.style_notes:
        sections.append(f"Style preferences: {memory.style_notes.strip()}")

    if memory.session_summaries:
        recent = memory.session_summaries[-3:]  # last 3 for prompt brevity
        joined = " | ".join(recent)
        sections.append(f"Recent sessions: {joined}")

    if not sections:
        return ""

    return "## Agent Memory\n" + "\n".join(f"- {s}" for s in sections)


# ---------------------------------------------------------------------------
# Memory updaters (called at session end by chat.py)
# ---------------------------------------------------------------------------

def apply_corrections(memory: AgentMemory, corrections: dict[str, str]) -> None:
    """Merge new tag corrections into memory (non-destructive union)."""
    memory.tag_corrections.update(corrections)


def add_rejected_tags(memory: AgentMemory, tags: list[str]) -> None:
    """Add tags to the rejected list, deduplicating."""
    existing = set(memory.rejected_tags)
    memory.rejected_tags.extend(t for t in tags if t not in existing)


def add_session_summary(memory: AgentMemory, summary: str) -> None:
    """Append a session digest, keeping only the last MAX_SUMMARIES entries."""
    if not summary.strip():
        return
    memory.session_summaries.append(summary.strip())
    memory.session_summaries = memory.session_summaries[-MAX_SUMMARIES:]
