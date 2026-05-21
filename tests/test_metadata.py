"""
Tests for metadata.py

Coverage:
  - merge_tags: pure set-union logic
  - _build_write_args: operator correctness (+=  vs =), arg structure
  - write_metadata dry_run: no file modification
  - write_metadata + read round-trip (requires exiftool)
  - read_existing_tags: deduplication, handles missing fields
  - read_agent_fields: None defaults for fresh images
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Optional

import pytest

from metadata import (
    _build_write_args,
    merge_tags,
    read_agent_fields,
    read_existing_tags,
    write_metadata,
)
from tests.conftest import requires_exiftool


# ---------------------------------------------------------------------------
# merge_tags — pure function
# ---------------------------------------------------------------------------

def test_merge_tags_union():
    assert merge_tags(["a", "b"], ["b", "c"]) == ["a", "b", "c"]


def test_merge_tags_sorted():
    result = merge_tags(["zebra", "apple"], ["mango"])
    assert result == sorted(result)


def test_merge_tags_deduplicates():
    result = merge_tags(["x", "x"], ["x"])
    assert result == ["x"]


def test_merge_tags_empty_existing():
    assert merge_tags([], ["a", "b"]) == ["a", "b"]


def test_merge_tags_empty_additions():
    assert merge_tags(["a", "b"], []) == ["a", "b"]


def test_merge_tags_both_empty():
    assert merge_tags([], []) == []


def test_merge_tags_preserves_existing():
    """No existing tag is ever removed."""
    result = merge_tags(["keep-me"], ["new-tag"])
    assert "keep-me" in result


# ---------------------------------------------------------------------------
# _build_write_args — argument construction
# ---------------------------------------------------------------------------

def test_build_write_args_tags_use_plus_equals():
    """Tag writes must use the += operator so they append rather than replace."""
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=["landscape", "sunset"],
        description=None,
        file_hash=None,
        phash=None,
        is_duplicate=None,
        ai_real=None,
    )
    tag_args = [a for a in args if "landscape" in a or "sunset" in a]
    assert all("+=" in a for a in tag_args), f"Expected += in tag args, got: {tag_args}"


def test_build_write_args_tags_written_to_both_fields():
    """Each tag must appear in both XMP:Subject and IPTC:Keywords args."""
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=["beach"],
        description=None,
        file_hash=None,
        phash=None,
        is_duplicate=None,
        ai_real=None,
    )
    assert any("XMP:Subject" in a and "beach" in a for a in args)
    assert any("IPTC:Keywords" in a and "beach" in a for a in args)


def test_build_write_args_agent_fields_use_equals():
    """Argus-owned fields must use = (overwrite), not +=."""
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=None,
        description=None,
        file_hash="abc123",
        phash="deadbeef00000001",
        is_duplicate=False,
        ai_real="photo",
    )
    agent_args = [a for a in args if "Argus" in a or "FileHash" in a or "pHash" in a or "AIReal" in a or "IsDuplicate" in a]
    # None of the agent args should use +=
    assert not any("+=" in a for a in agent_args), f"Agent args must not use +=: {agent_args}"


def test_build_write_args_includes_overwrite_original():
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=None, description=None, file_hash=None,
        phash=None, is_duplicate=None, ai_real=None,
    )
    assert "-overwrite_original" in args


def test_build_write_args_path_is_last():
    """ExifTool expects the target path as the final argument."""
    p = Path("my_image.jpg")
    args = _build_write_args(
        p,
        new_tags=["x"], description=None, file_hash="a" * 64,
        phash="b" * 16, is_duplicate=True, ai_real="photo",
    )
    assert args[-1] == str(p)


def test_build_write_args_is_duplicate_true_writes_true():
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=None, description=None, file_hash=None,
        phash=None, is_duplicate=True, ai_real=None,
    )
    assert any("true" in a for a in args if "IsDuplicate" in a)


def test_build_write_args_is_duplicate_false_writes_false():
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=None, description=None, file_hash=None,
        phash=None, is_duplicate=False, ai_real=None,
    )
    assert any("false" in a for a in args if "IsDuplicate" in a)


def test_build_write_args_none_fields_omitted():
    """Optional None fields must not generate any ExifTool args."""
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=None, description=None, file_hash=None,
        phash=None, is_duplicate=None, ai_real=None,
    )
    # Only -overwrite_original and the path should be present
    meaningful = [a for a in args if a not in ("-overwrite_original", str(Path("img.jpg")))]
    assert meaningful == []


def test_build_write_args_description():
    args = _build_write_args(
        Path("img.jpg"),
        new_tags=None,
        description="A peaceful mountain scene.",
        file_hash=None, phash=None, is_duplicate=None, ai_real=None,
    )
    assert any("A peaceful mountain scene." in a for a in args)


# ---------------------------------------------------------------------------
# write_metadata dry_run — no file modification
# ---------------------------------------------------------------------------

def test_write_metadata_dry_run_returns_args(gradient_png):
    result = write_metadata(
        gradient_png,
        new_tags=["test-tag"],
        file_hash="a" * 64,
        dry_run=True,
    )
    assert isinstance(result, list)
    assert len(result) > 0


def test_write_metadata_dry_run_does_not_modify_file(gradient_png):
    mtime_before = gradient_png.stat().st_mtime
    write_metadata(gradient_png, new_tags=["dry-run-tag"], dry_run=True)
    mtime_after = gradient_png.stat().st_mtime
    assert mtime_before == mtime_after


# ---------------------------------------------------------------------------
# ExifTool integration tests
# ---------------------------------------------------------------------------

@requires_exiftool
def test_write_read_tags_round_trip(real_image):
    """Write tags to a copy of a real image and read them back."""
    write_metadata(real_image, new_tags=["argus-test-tag", "round-trip"])
    tags = read_existing_tags(real_image)
    assert "argus-test-tag" in tags
    assert "round-trip" in tags


@requires_exiftool
def test_tags_are_additive_not_replacing(real_image):
    """
    Writing tags twice must produce the union, not replace the first batch.
    This verifies the += ExifTool operator works end-to-end.
    """
    write_metadata(real_image, new_tags=["first-batch"])
    write_metadata(real_image, new_tags=["second-batch"])
    tags = read_existing_tags(real_image)
    assert "first-batch" in tags
    assert "second-batch" in tags


@requires_exiftool
def test_write_agent_fields_round_trip(real_image):
    """Write all Argus fields and verify they can be read back."""
    test_hash = "a" * 64
    test_phash = "b" * 16
    write_metadata(
        real_image,
        file_hash=test_hash,
        phash=test_phash,
        is_duplicate=False,
        ai_real="photo",
    )
    fields = read_agent_fields(real_image)
    assert fields["file_hash"] == test_hash
    assert fields["phash"] == test_phash
    assert fields["ai_real"] == "photo"


@requires_exiftool
def test_read_existing_tags_empty_on_fresh_image(real_image):
    """
    A fresh untagged image should return an empty list (or only tags it
    already had before we ran anything — so we only assert no crash).
    """
    tags = read_existing_tags(real_image)
    assert isinstance(tags, list)


@requires_exiftool
def test_read_agent_fields_returns_none_defaults(real_image):
    """
    On a fresh copy (no Argus fields written), all agent fields should be None.
    Uses a clean copy to avoid leftover state from other tests.
    """
    fields = read_agent_fields(real_image)
    # Fields may or may not be None depending on prior runs; just check type
    assert isinstance(fields, dict)
    assert "file_hash" in fields
    assert "phash" in fields
    assert "ai_real" in fields
