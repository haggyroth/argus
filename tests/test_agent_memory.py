"""
Tests for agent_memory.py

Coverage:
  - load_memory: missing file returns blank AgentMemory
  - save_memory / load_memory: round-trip fidelity
  - save_memory: trims session_summaries to MAX_SUMMARIES
  - format_for_prompt: empty memory → empty string; populated → readable block
  - add_session_summary, apply_corrections, add_rejected_tags helpers
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_memory import (
    MAX_SUMMARIES,
    AgentMemory,
    add_rejected_tags,
    add_session_summary,
    apply_corrections,
    format_for_prompt,
    load_memory,
    save_memory,
)


# ---------------------------------------------------------------------------
# load_memory — missing file
# ---------------------------------------------------------------------------

def test_load_missing_file_returns_blank(tmp_path):
    mem = load_memory(tmp_path / "nonexistent.yaml")
    assert isinstance(mem, AgentMemory)
    assert mem.tag_corrections == {}
    assert mem.rejected_tags == []
    assert mem.style_notes == ""
    assert mem.session_summaries == []


# ---------------------------------------------------------------------------
# save / load round-trip
# ---------------------------------------------------------------------------

def test_round_trip_full(tmp_path):
    p = tmp_path / "memory.yaml"
    mem = AgentMemory(
        tag_corrections={"abstract": "geometric-pattern", "dog": "border-collie"},
        rejected_tags=["blurry", "overexposed"],
        style_notes="Prefer specific over generic tags.",
        session_summaries=["Session 1: tagged 10 images."],
    )
    save_memory(mem, p)
    loaded = load_memory(p)

    assert loaded.tag_corrections == mem.tag_corrections
    assert loaded.rejected_tags == mem.rejected_tags
    assert loaded.style_notes == mem.style_notes
    assert loaded.session_summaries == mem.session_summaries


def test_round_trip_empty(tmp_path):
    p = tmp_path / "memory.yaml"
    save_memory(AgentMemory(), p)
    loaded = load_memory(p)
    assert loaded.tag_corrections == {}
    assert loaded.rejected_tags == []
    assert loaded.style_notes == ""
    assert loaded.session_summaries == []


def test_save_creates_parent_dirs(tmp_path):
    p = tmp_path / "nested" / "deeply" / "memory.yaml"
    save_memory(AgentMemory(style_notes="test"), p)
    assert p.exists()


def test_load_partial_yaml_fills_defaults(tmp_path):
    """A YAML file with only some fields present must not crash on load."""
    p = tmp_path / "partial.yaml"
    p.write_text("style_notes: just a note\n", encoding="utf-8")
    loaded = load_memory(p)
    assert loaded.style_notes == "just a note"
    assert loaded.tag_corrections == {}
    assert loaded.rejected_tags == []


# ---------------------------------------------------------------------------
# save_memory trims summaries
# ---------------------------------------------------------------------------

def test_save_trims_session_summaries(tmp_path):
    p = tmp_path / "memory.yaml"
    mem = AgentMemory(session_summaries=[f"Session {i}" for i in range(MAX_SUMMARIES + 3)])
    save_memory(mem, p)
    loaded = load_memory(p)
    assert len(loaded.session_summaries) == MAX_SUMMARIES
    # Most recent should be kept
    assert loaded.session_summaries[-1] == f"Session {MAX_SUMMARIES + 2}"


# ---------------------------------------------------------------------------
# format_for_prompt
# ---------------------------------------------------------------------------

def test_format_empty_memory_returns_empty_string():
    assert format_for_prompt(AgentMemory()) == ""


def test_format_includes_corrections():
    mem = AgentMemory(tag_corrections={"foo": "bar"})
    text = format_for_prompt(mem)
    assert "foo" in text
    assert "bar" in text


def test_format_includes_rejected_tags():
    mem = AgentMemory(rejected_tags=["blurry"])
    text = format_for_prompt(mem)
    assert "blurry" in text


def test_format_includes_style_notes():
    mem = AgentMemory(style_notes="Prefer landscape over nature.")
    text = format_for_prompt(mem)
    assert "Prefer landscape over nature." in text


def test_format_includes_session_summaries():
    mem = AgentMemory(session_summaries=["Session 1: done.", "Session 2: done."])
    text = format_for_prompt(mem)
    assert "Session" in text


def test_format_has_section_header():
    mem = AgentMemory(style_notes="anything")
    assert "## Agent Memory" in format_for_prompt(mem)


def test_format_limits_recent_sessions_to_3():
    """Only the last 3 session summaries should appear in the prompt."""
    summaries = [f"S{i}" for i in range(6)]
    mem = AgentMemory(session_summaries=summaries)
    text = format_for_prompt(mem)
    # S3, S4, S5 should be in; S0, S1, S2 should not
    assert "S5" in text
    assert "S0" not in text


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def test_add_session_summary_appends():
    mem = AgentMemory()
    add_session_summary(mem, "First session.")
    assert mem.session_summaries == ["First session."]


def test_add_session_summary_trims_to_max():
    mem = AgentMemory(session_summaries=[f"S{i}" for i in range(MAX_SUMMARIES)])
    add_session_summary(mem, "New session.")
    assert len(mem.session_summaries) == MAX_SUMMARIES
    assert mem.session_summaries[-1] == "New session."


def test_apply_corrections_merges():
    mem = AgentMemory(tag_corrections={"a": "b"})
    apply_corrections(mem, {"c": "d", "a": "updated"})
    assert mem.tag_corrections["c"] == "d"
    assert mem.tag_corrections["a"] == "updated"


def test_add_rejected_tags_deduplicates():
    mem = AgentMemory(rejected_tags=["blurry"])
    add_rejected_tags(mem, ["blurry", "noisy"])
    assert mem.rejected_tags.count("blurry") == 1
    assert "noisy" in mem.rejected_tags
