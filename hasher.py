"""
hasher.py
---------
Computes SHA-256 (exact duplicate) and pHash (near-duplicate) for images.

Tracks all hashes seen in a run so duplicates can be flagged in real time
without any database — the registry lives in memory for the duration of
the process.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config import PHASH_HAMMING_THRESHOLD


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class HashResult:
    file_hash: str                  # SHA-256 hex digest
    phash: str                      # pHash hex string (16 hex chars = 64 bits)
    is_exact_duplicate: bool = False
    is_near_duplicate: bool = False
    duplicate_of: Optional[str] = None   # file_hash of the canonical file


# ---------------------------------------------------------------------------
# Hasher
# ---------------------------------------------------------------------------

class ImageHasher:
    """
    Stateful hasher that remembers every hash seen during a run.

    Must be instantiated once per agent run and shared across all images
    so that duplicate detection works across the full corpus.

    Usage::

        hasher = ImageHasher()
        result = hasher.process(image_file.path)
    """

    def __init__(self):
        # SHA-256 → first seen path (canonical)
        self._seen_hashes: dict[str, Path] = {}
        # list of (phash_int, sha256, path) for Hamming distance checks
        self._seen_phashes: list[tuple[int, str, Path]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        path: Path,
        existing_file_hash: Optional[str] = None,
        existing_phash: Optional[str] = None,
    ) -> HashResult:
        """
        Compute (or reuse) hashes for the given image and check for duplicates.

        If ``existing_file_hash`` / ``existing_phash`` are provided (read from
        metadata on a previous run), skip recomputation for efficiency.

        Returns a HashResult indicating duplicate status.
        """
        # --- Exact hash ---------------------------------------------------
        file_hash = existing_file_hash or _sha256(path)

        exact_dup = False
        canonical_hash: Optional[str] = None

        if file_hash in self._seen_hashes:
            exact_dup = True
            canonical_hash = file_hash
        else:
            self._seen_hashes[file_hash] = path

        # --- Perceptual hash ----------------------------------------------
        phash_str = existing_phash or _phash(path)
        phash_int = int(phash_str, 16)

        near_dup = False
        if not exact_dup:
            near_dup, canonical_hash = self._check_near_duplicate(phash_int, file_hash)

        # Register phash only for canonical files
        if not exact_dup and not near_dup:
            self._seen_phashes.append((phash_int, file_hash, path))

        return HashResult(
            file_hash=file_hash,
            phash=phash_str,
            is_exact_duplicate=exact_dup,
            is_near_duplicate=near_dup,
            duplicate_of=canonical_hash,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_near_duplicate(
        self, phash_int: int, file_hash: str
    ) -> tuple[bool, Optional[str]]:
        """
        Compare phash_int against all previously seen pHashes.
        Returns (is_near_dup, canonical_file_hash).
        """
        for seen_int, seen_hash, _ in self._seen_phashes:
            dist = _hamming_distance(phash_int, seen_int)
            if dist <= PHASH_HAMMING_THRESHOLD:
                return True, seen_hash
        return False, None


# ---------------------------------------------------------------------------
# Hashing functions
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    """Compute SHA-256 of raw file bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _phash(path: Path) -> str:
    """
    Compute a 64-bit perceptual hash (DCT-based pHash) of an image.

    Returns a 16-character hex string.

    Algorithm:
      1. Convert to grayscale, resize to 32×32
      2. Apply 2D DCT via scipy (low-freq coefficients carry perceptual content)
      3. Take top-left 8×8 of DCT output
      4. Threshold each of the 64 values against the block median → bit vector
      5. Pack into a 64-bit int, encode as 16-char hex string
    """
    import numpy as np
    from PIL import Image
    from scipy.fft import dct as scipy_dct

    with Image.open(path) as img:
        gray = img.convert("L").resize((32, 32), Image.LANCZOS)

    pixels = np.array(gray, dtype=float)
    # Apply 1D DCT along each axis separately (canonical pHash; equivalent to 2D DCT)
    coeffs = scipy_dct(scipy_dct(pixels, axis=0), axis=1)
    low_freq = coeffs[:8, :8]

    # Median is robust to the large DC component that would bias a mean threshold
    median = np.median(low_freq)
    bits = (low_freq > median).flatten()

    value = int(sum(int(b) << (63 - i) for i, b in enumerate(bits)))
    return f"{value:016x}"


def _hamming_distance(a: int, b: int) -> int:
    """Count differing bits between two integers (population count of XOR)."""
    return bin(a ^ b).count("1")
