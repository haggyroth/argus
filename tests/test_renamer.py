"""
Tests for renamer.py

Coverage:
  - build_new_filename: format correctness, padding, extension handling
  - FileRenamer.rename: no-op when already correct, dry-run, collision detection
  - FileRenamer: actual file move on disk
  - _safe_rename: FileNotFoundError when source gone
"""

from __future__ import annotations

from pathlib import Path

import pytest

from renamer import FileRenamer, _safe_rename, build_new_filename, build_new_path
from scanner import ImageFile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_image_file(path: Path, folder_name: str = "my_folder", seq: int = 1) -> ImageFile:
    return ImageFile(path=path, folder_name=folder_name, sequence_number=seq)


# ---------------------------------------------------------------------------
# build_new_filename
# ---------------------------------------------------------------------------

def test_build_filename_format(tmp_path):
    p = tmp_path / "anything.jpg"
    img = make_image_file(p, folder_name="sunset_lake", seq=7)
    assert build_new_filename(img) == "sunset_lake_007.jpg"


def test_build_filename_zero_padding_single_digit(tmp_path):
    p = tmp_path / "x.jpg"
    assert build_new_filename(make_image_file(p, seq=1)) == "my_folder_001.jpg"


def test_build_filename_zero_padding_double_digit(tmp_path):
    p = tmp_path / "x.jpg"
    assert build_new_filename(make_image_file(p, seq=42)) == "my_folder_042.jpg"


def test_build_filename_triple_digit_no_padding(tmp_path):
    p = tmp_path / "x.jpg"
    assert build_new_filename(make_image_file(p, seq=100)) == "my_folder_100.jpg"


def test_build_filename_preserves_extension_lowercase(tmp_path):
    p = tmp_path / "photo.PNG"
    img = make_image_file(p, folder_name="folder", seq=1)
    # extension comes from path.suffix.lower() via ImageFile.extension
    assert build_new_filename(img).endswith(".png")


def test_build_new_path_stays_in_same_directory(tmp_path):
    p = tmp_path / "old_name.jpg"
    img = make_image_file(p, folder_name="photos", seq=3)
    new_path = build_new_path(img)
    assert new_path.parent == tmp_path


# ---------------------------------------------------------------------------
# FileRenamer.rename — no-op when name already correct
# ---------------------------------------------------------------------------

def test_rename_no_op_when_name_already_correct(tmp_path):
    target_name = "my_folder_001.jpg"
    p = tmp_path / target_name
    p.touch()
    img = make_image_file(p, folder_name="my_folder", seq=1)

    renamer = FileRenamer()
    result = renamer.rename(img, dry_run=False)
    assert result == p
    assert p.exists()


# ---------------------------------------------------------------------------
# FileRenamer.rename — dry run
# ---------------------------------------------------------------------------

def test_rename_dry_run_returns_target_path(tmp_path):
    p = tmp_path / "old.jpg"
    p.touch()
    img = make_image_file(p, folder_name="vacation", seq=5)

    renamer = FileRenamer()
    result = renamer.rename(img, dry_run=True)

    expected = tmp_path / "vacation_005.jpg"
    assert result == expected


def test_rename_dry_run_does_not_move_file(tmp_path):
    p = tmp_path / "old.jpg"
    p.touch()
    img = make_image_file(p, folder_name="vacation", seq=5)

    FileRenamer().rename(img, dry_run=True)
    assert p.exists()


# ---------------------------------------------------------------------------
# FileRenamer.rename — actual move
# ---------------------------------------------------------------------------

def test_rename_moves_file(tmp_path):
    p = tmp_path / "original.jpg"
    p.touch()
    img = make_image_file(p, folder_name="trip", seq=2)

    renamer = FileRenamer()
    new_path = renamer.rename(img, dry_run=False)

    assert new_path == tmp_path / "trip_002.jpg"
    assert new_path.exists()
    assert not p.exists()


# ---------------------------------------------------------------------------
# FileRenamer collision detection
# ---------------------------------------------------------------------------

def test_rename_collision_returns_none_disk_conflict(tmp_path):
    """
    If the target name already exists on disk (different source), rename
    should return None rather than overwriting.
    """
    # Pre-create the target
    (tmp_path / "my_folder_001.jpg").touch()

    p = tmp_path / "other.jpg"
    p.touch()
    img = make_image_file(p, folder_name="my_folder", seq=1)

    renamer = FileRenamer()
    result = renamer.rename(img, dry_run=False)
    assert result is None
    # Original file must be untouched
    assert p.exists()


def test_rename_collision_two_planned_renames(tmp_path):
    """
    Two different source files mapping to the same target: the second should
    return None without overwriting the first planned rename.
    """
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    a.touch()
    b.touch()

    img_a = make_image_file(a, folder_name="folder", seq=1)
    img_b = make_image_file(b, folder_name="folder", seq=1)

    renamer = FileRenamer()
    result_a = renamer.rename(img_a, dry_run=True)
    result_b = renamer.rename(img_b, dry_run=True)

    assert result_a == tmp_path / "folder_001.jpg"
    assert result_b is None


# ---------------------------------------------------------------------------
# _safe_rename
# ---------------------------------------------------------------------------

def test_safe_rename_raises_if_source_gone(tmp_path):
    missing = tmp_path / "gone.jpg"
    target = tmp_path / "target.jpg"
    with pytest.raises(FileNotFoundError):
        _safe_rename(missing, target)


def test_safe_rename_executes_move(tmp_path):
    src = tmp_path / "src.jpg"
    src.touch()
    dst = tmp_path / "dst.jpg"

    result = _safe_rename(src, dst)
    assert result == dst
    assert dst.exists()
    assert not src.exists()
