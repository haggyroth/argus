"""
Tests for pipeline.py resume support (Phase 3).

Verifies that images with Argus:FileHash already written to their metadata
are skipped on a second run, and that --force overrides the skip.

These tests hit ExifTool (to write/read metadata) but intentionally avoid
loading CLIP or the LLM — the skip guard fires before those stages.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from metadata import write_metadata
from pipeline import Pipeline
from scanner import ImageFile
from tests.conftest import requires_exiftool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image_file(path: Path) -> ImageFile:
    """Minimal ImageFile for pipeline.process() — no pre-populated metadata."""
    return ImageFile(path=path, folder_name="test_folder", sequence_number=1)


def _make_pipeline(*, dry_run: bool = True, force: bool = False) -> Pipeline:
    """
    Pipeline in dry-run mode so no files are touched during skip tests.
    warm_up() is deliberately NOT called — CLIP and LLM must never load
    on the skip path.
    """
    return Pipeline(dry_run=dry_run, force=force)


# ---------------------------------------------------------------------------
# Resume guard: skip when FileHash present
# ---------------------------------------------------------------------------

@requires_exiftool
def test_image_with_hash_is_skipped(real_image):
    """
    An image that already has Argus:FileHash in its metadata must be
    flagged as skipped and must not invoke CLIP or the LLM.
    """
    write_metadata(real_image, file_hash="a" * 64)

    pipeline = _make_pipeline()
    entry = pipeline.process(_make_image_file(real_image))

    assert entry.skipped is True
    assert entry.error is None


@requires_exiftool
def test_skipped_image_has_no_new_tags(real_image):
    """
    A skipped image must not accumulate new tags — we only run the rename
    stage, which does not write tags.
    """
    write_metadata(real_image, file_hash="a" * 64)

    pipeline = _make_pipeline()
    entry = pipeline.process(_make_image_file(real_image))

    assert entry.skipped is True
    assert entry.added_tags == []


@requires_exiftool
def test_image_without_hash_is_not_skipped(real_image):
    """
    An image with no Argus:FileHash must go through the full pipeline
    (not be marked skipped), even if it has other metadata.
    """
    # Write tags but deliberately omit file_hash
    write_metadata(real_image, new_tags=["some-existing-tag"])

    pipeline = _make_pipeline()
    entry = pipeline.process(_make_image_file(real_image))

    assert entry.skipped is False


# ---------------------------------------------------------------------------
# --force flag overrides the skip
# ---------------------------------------------------------------------------

@requires_exiftool
def test_force_flag_overrides_skip(real_image):
    """
    With force=True, an image that already has Argus:FileHash must NOT be
    skipped — it should be reprocessed from scratch.
    """
    write_metadata(real_image, file_hash="a" * 64)

    pipeline = _make_pipeline(force=True)
    entry = pipeline.process(_make_image_file(real_image))

    assert entry.skipped is False


# ---------------------------------------------------------------------------
# Idempotency: second run produces no errors
# ---------------------------------------------------------------------------

@requires_exiftool
def test_second_run_on_tagged_image_is_error_free(real_image):
    """
    Running the pipeline twice on the same image must produce no errors.
    The second run should skip the image without touching anything.
    """
    write_metadata(real_image, file_hash="b" * 64)

    p1 = _make_pipeline()
    e1 = p1.process(_make_image_file(real_image))

    p2 = _make_pipeline()
    e2 = p2.process(_make_image_file(real_image))

    assert e1.error is None
    assert e2.error is None
    assert e2.skipped is True
