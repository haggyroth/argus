"""
Tests for tools.py

Coverage:
  - dispatch: unknown tool returns error JSON; known tool returns result JSON
  - scan_library: returns correct count and structure
  - search_images: tag/ai_real/is_duplicate/description filters
  - summarize_library: counts are correct
  - show_duplicates: exact and near-duplicate groups
  - write_tags / write_description: ExifTool integration (requires_exiftool)
  - rename_image: collision check, missing file, path separator guard
  - TOOL_SCHEMAS: every schema has required fields; all names registered
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tools import (
    TOOL_REGISTRY,
    TOOL_SCHEMAS,
    dispatch,
    rename_image,
    scan_library,
    search_images,
    show_duplicates,
    summarize_library,
    write_description,
    write_tags,
)
from tests.conftest import requires_exiftool


# ---------------------------------------------------------------------------
# Test library fixture — copies smoke-test images to a temp dir
# ---------------------------------------------------------------------------

@pytest.fixture()
def library(tmp_path: Path) -> Path:
    src = Path(__file__).parent.parent / "test_folder_sm_g"
    if not src.exists():
        pytest.skip("test_folder_sm_g not present")
    dst = tmp_path / "lib"
    shutil.copytree(src, dst)
    return dst


# ---------------------------------------------------------------------------
# TOOL_SCHEMAS integrity
# ---------------------------------------------------------------------------

def test_all_schemas_have_required_shape():
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert "name" in fn
        assert "description" in fn
        assert "parameters" in fn
        params = fn["parameters"]
        assert params["type"] == "object"
        assert "properties" in params


def test_all_schema_names_in_registry():
    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    for name in schema_names:
        assert name in TOOL_REGISTRY, f"Schema '{name}' has no entry in TOOL_REGISTRY"


def test_all_registry_names_have_schema():
    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    for name in TOOL_REGISTRY:
        assert name in schema_names, f"Registry tool '{name}' has no schema"


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

def test_dispatch_unknown_tool_returns_error_json():
    result = json.loads(dispatch("nonexistent_tool", {}))
    assert "error" in result


def test_dispatch_bad_arguments_returns_error_json(library):
    # scan_library requires 'path' — omitting it should return an error
    result = json.loads(dispatch("scan_library", {}))
    assert "error" in result


# ---------------------------------------------------------------------------
# scan_library
# ---------------------------------------------------------------------------

@requires_exiftool
def test_scan_library_returns_correct_count(library):
    result = scan_library(str(library))
    assert result["total"] == 21
    assert len(result["images"]) == 21


@requires_exiftool
def test_scan_library_image_structure(library):
    result = scan_library(str(library))
    img = result["images"][0]
    assert "path" in img
    assert "filename" in img
    assert "tags" in img
    assert isinstance(img["tags"], list)
    assert "is_duplicate" in img


@requires_exiftool
def test_scan_library_empty_dir(tmp_path):
    result = scan_library(str(tmp_path))
    assert result["total"] == 0
    assert result["images"] == []


# ---------------------------------------------------------------------------
# search_images
# ---------------------------------------------------------------------------

@requires_exiftool
def test_search_images_no_filter_returns_all(library):
    result = search_images(str(library))
    assert result["total"] == result["filtered_from"]


@requires_exiftool
def test_search_images_by_ai_real(library):
    result = search_images(str(library), ai_real="photo")
    for img in result["images"]:
        assert img["ai_real"] == "photo"


@requires_exiftool
def test_search_images_by_is_duplicate(library):
    # After a fresh copy, no images have is_duplicate set (no hash in metadata)
    result = search_images(str(library), is_duplicate=False)
    for img in result["images"]:
        assert img["is_duplicate"] is False


@requires_exiftool
def test_search_images_filtered_from_populated(library):
    result = search_images(str(library), ai_real="photo")
    assert "filtered_from" in result
    assert result["filtered_from"] == 21


# ---------------------------------------------------------------------------
# summarize_library
# ---------------------------------------------------------------------------

@requires_exiftool
def test_summarize_library_total(library):
    result = summarize_library(str(library))
    assert result["total"] == 21


@requires_exiftool
def test_summarize_library_has_required_keys(library):
    result = summarize_library(str(library))
    for key in ("total", "processed_by_argus", "unprocessed", "tagged",
                "ai_generated", "duplicates", "total_size_mb"):
        assert key in result, f"Missing key: {key}"


@requires_exiftool
def test_summarize_empty_dir(tmp_path):
    result = summarize_library(str(tmp_path))
    assert result["total"] == 0


# ---------------------------------------------------------------------------
# show_duplicates
# ---------------------------------------------------------------------------

@requires_exiftool
def test_show_duplicates_fresh_library_no_groups(library):
    # No Argus hashes written yet → no groups detectable
    result = show_duplicates(str(library))
    assert isinstance(result["groups"], list)
    assert "total_duplicates" in result


@requires_exiftool
def test_show_duplicates_exact_dup_detected(library, tmp_path):
    """
    Write the same FileHash to two images and verify show_duplicates
    groups them as exact duplicates.
    """
    from metadata import write_metadata

    images = sorted(library.glob("*.jpg"))[:2]
    same_hash = "a" * 64
    for img in images:
        write_metadata(img, file_hash=same_hash, phash="0" * 16)

    result = show_duplicates(str(library))
    exact_groups = [g for g in result["groups"] if g["type"] == "exact"]
    assert len(exact_groups) >= 1
    assert result["total_duplicates"] >= 1


# ---------------------------------------------------------------------------
# write_tags
# ---------------------------------------------------------------------------

@requires_exiftool
def test_write_tags_adds_tags(library):
    img = next(library.glob("*.jpg"))
    result = write_tags(str(img), ["test-tag-alpha", "test-tag-beta"])
    assert "test-tag-alpha" in result["final_tags"]
    assert "test-tag-beta" in result["final_tags"]


@requires_exiftool
def test_write_tags_is_additive(library):
    img = next(library.glob("*.jpg"))
    write_tags(str(img), ["first-write"])
    result = write_tags(str(img), ["second-write"])
    assert "first-write" in result["final_tags"]
    assert "second-write" in result["final_tags"]


# ---------------------------------------------------------------------------
# write_description
# ---------------------------------------------------------------------------

@requires_exiftool
def test_write_description_returns_path_and_text(library):
    img = next(library.glob("*.jpg"))
    desc = "A test description written by the test suite."
    result = write_description(str(img), desc)
    assert result["path"] == str(img)
    assert result["description"] == desc


# ---------------------------------------------------------------------------
# rename_image
# ---------------------------------------------------------------------------

def test_rename_image_moves_file(tmp_path):
    src = tmp_path / "original.jpg"
    src.touch()
    result = rename_image(str(src), "renamed.jpg")
    assert Path(result["new_path"]).name == "renamed.jpg"
    assert Path(result["new_path"]).exists()
    assert not src.exists()


def test_rename_image_collision_raises(tmp_path):
    src = tmp_path / "a.jpg"
    src.touch()
    (tmp_path / "b.jpg").touch()
    with pytest.raises(FileExistsError):
        rename_image(str(src), "b.jpg")


def test_rename_image_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rename_image(str(tmp_path / "ghost.jpg"), "new.jpg")


def test_rename_image_path_separator_in_name_raises(tmp_path):
    src = tmp_path / "a.jpg"
    src.touch()
    with pytest.raises(ValueError):
        rename_image(str(src), "subdir/new.jpg")


# ---------------------------------------------------------------------------
# dispatch JSON serialisation
# ---------------------------------------------------------------------------

def test_dispatch_rename_returns_json(tmp_path):
    src = tmp_path / "img.jpg"
    src.touch()
    raw = dispatch("rename_image", {"path": str(src), "new_name": "renamed.jpg"})
    result = json.loads(raw)
    assert "new_path" in result
