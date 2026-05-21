"""
scanner.py
----------
Recursively walks one or more root directories, identifies supported image
files, and yields ImageFile objects ready for the pipeline.

Maintains per-folder sequence counters used later by the renamer.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional

from config import SUPPORTED_EXTENSIONS


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ImageFile:
    """
    Lightweight descriptor for a discovered image file.

    Populated by the scanner and then enriched by each pipeline stage
    (hashing, tagging, metadata, renaming).
    """

    path: Path
    folder_name: str          # normalized parent folder name (used as tag + rename prefix)
    sequence_number: int      # 1-based index within the folder

    # Populated by metadata stage
    existing_tags: list[str] = field(default_factory=list)
    existing_file_hash: Optional[str] = None
    existing_phash: Optional[str] = None
    already_classified: bool = False   # True if AIReal field is already present

    @property
    def extension(self) -> str:
        return self.path.suffix.lower()

    @property
    def stem(self) -> str:
        return self.path.stem

    def __repr__(self) -> str:
        return f"<ImageFile {self.path.name} ({self.folder_name} #{self.sequence_number})>"


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------

class FileScanner:
    """
    Walks root directories recursively, discovers image files, and assigns
    per-folder sequence numbers.

    Usage::

        scanner = FileScanner(roots=[Path("/photos")])
        for image_file in scanner.scan():
            pipeline.process(image_file)
    """

    def __init__(self, roots: list[Path]):
        if not roots:
            raise ValueError("At least one root directory must be provided.")
        self.roots = roots
        # folder path → current sequence counter (1-based)
        self._counters: dict[Path, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(self) -> Generator[ImageFile, None, None]:
        """
        Yield ImageFile objects for every supported image found under roots.
        Files are yielded in sorted order (deterministic across runs).
        """
        for root in self.roots:
            root = root.resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Root directory not found: {root}")
            yield from self._walk(root)

    def total_count(self) -> int:
        """
        Pre-scan all roots and return the total number of supported images.
        Useful for progress-bar setup before a full scan.
        """
        return sum(1 for _ in self.scan())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _walk(self, root: Path) -> Generator[ImageFile, None, None]:
        """Recursively walk a single root directory."""
        # Sort for determinism
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            yield self._make_image_file(path)

    def _make_image_file(self, path: Path) -> ImageFile:
        """Create an ImageFile with a fresh sequence number for its folder."""
        folder = path.parent
        self._counters[folder] += 1
        seq = self._counters[folder]
        folder_name = _normalize_folder_name(folder.name)
        return ImageFile(
            path=path,
            folder_name=folder_name,
            sequence_number=seq,
        )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _normalize_folder_name(name: str) -> str:
    """
    Convert a folder name into a safe, lowercase tag/filename prefix.

    Examples:
        "Sunset Lake 2024"  →  "sunset_lake_2024"
        "My Photos!"        →  "my_photos"
        "família"           →  "familia"   (basic ASCII fallback)
    """
    import re
    import unicodedata

    # Normalize unicode → ASCII approximation
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", errors="ignore").decode("ascii")

    # Lowercase, replace non-alphanumeric runs with underscores
    name = re.sub(r"[^a-z0-9]+", "_", name.lower())
    name = name.strip("_")

    return name or "untitled"
