"""
renamer.py
----------
Generates new filenames and performs collision-safe renames.

Rename scheme: {normalized_folder_name}_{zero_padded_sequence}.{ext}
Example:       sunset_lake_007.jpg

Renaming only happens AFTER metadata has been successfully written
to ensure consistent state. If metadata write fails, rename is skipped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from config import SEQUENCE_PAD_WIDTH
from scanner import ImageFile


# ---------------------------------------------------------------------------
# Filename generation
# ---------------------------------------------------------------------------

def build_new_filename(image_file: ImageFile) -> str:
    """
    Generate the target filename for an image.

    Format: {folder_name}_{seq:0Nd}{ext}
    Example: "sunset_lake_007.jpg"

    The folder_name and sequence_number are already normalized by the scanner.
    """
    seq = str(image_file.sequence_number).zfill(SEQUENCE_PAD_WIDTH)
    return f"{image_file.folder_name}_{seq}{image_file.extension}"


def build_new_path(image_file: ImageFile) -> Path:
    """
    Return the full target path for a renamed image.
    The file stays in its original directory.
    """
    return image_file.path.parent / build_new_filename(image_file)


# ---------------------------------------------------------------------------
# Renamer
# ---------------------------------------------------------------------------

class FileRenamer:
    """
    Handles collision detection and the actual file rename.

    Tracks all planned renames within a run to prevent accidental collisions
    when two files in the same folder would map to the same target name.

    Usage::

        renamer = FileRenamer()
        new_path = renamer.rename(image_file, dry_run=False)
    """

    def __init__(self):
        # Maps target path → source path to detect collisions
        self._planned: dict[Path, Path] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rename(
        self,
        image_file: ImageFile,
        dry_run: bool = False,
    ) -> Optional[Path]:
        """
        Rename the image file to its generated target name.

        Returns the new path on success, or the original path if:
          - The name is already correct (no rename needed).
          - A collision is detected (logs a warning, skips rename).
          - dry_run is True (plan is logged but file is not moved).

        Args:
            image_file: The image to rename (must have been metadata-written).
            dry_run:    If True, return the planned path without renaming.

        Raises:
            FileNotFoundError: if the source file doesn't exist at rename time.
        """
        source = image_file.path
        target = build_new_path(image_file)

        # Already has the correct name → skip
        if source == target:
            return source

        # Collision check
        collision = self._check_collision(source, target)
        if collision:
            return None   # Caller logs the warning via the returned None

        # Register the planned rename
        self._planned[target] = source

        if dry_run:
            return target

        # Execute the rename
        return _safe_rename(source, target)

    def plan(self, image_file: ImageFile) -> tuple[Path, Path]:
        """
        Return (source, target) for dry-run display without registering.
        """
        return image_file.path, build_new_path(image_file)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_collision(self, source: Path, target: Path) -> bool:
        """
        Return True if target is already claimed by a different source file,
        or if the target path exists on disk (and is not the source itself).
        """
        if target in self._planned and self._planned[target] != source:
            return True
        if target.exists() and target != source:
            return True
        return False


# ---------------------------------------------------------------------------
# Pure rename function
# ---------------------------------------------------------------------------

def _safe_rename(source: Path, target: Path) -> Path:
    """
    Rename source → target.

    Path.rename() is atomic on POSIX (same filesystem) but raises
    FileExistsError on Windows if target already exists. The caller
    (FileRenamer.rename) always checks for collisions before calling
    here, so the TOCTOU window is narrow and acceptable for a local
    batch tool. The non-overwriting behaviour on Windows is correct:
    we want the rename to fail loudly rather than silently clobber a file.

    Raises:
        FileNotFoundError: if source has disappeared by rename time.
        OSError: for other filesystem errors.
    """
    if not source.exists():
        raise FileNotFoundError(f"File vanished before rename: {source}")

    source.rename(target)
    return target
