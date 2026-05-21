"""
Tests for hasher.py

Coverage:
  - _hamming_distance: pure bit-counting function
  - _phash: stability, format, near-duplicate sensitivity
  - ImageHasher.process: exact-dup detection, near-dup detection, unique paths
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from hasher import ImageHasher, _hamming_distance, _phash, _sha256
from tests.conftest import requires_exiftool  # noqa: F401 — used as marker below


# ---------------------------------------------------------------------------
# _hamming_distance — pure function, no I/O
# ---------------------------------------------------------------------------

def test_hamming_identical():
    assert _hamming_distance(0xABCD, 0xABCD) == 0


def test_hamming_one_bit():
    # Flip exactly one bit
    assert _hamming_distance(0b0001, 0b0000) == 1


def test_hamming_all_64_bits():
    assert _hamming_distance(0, 0xFFFFFFFFFFFFFFFF) == 64


def test_hamming_known_value():
    # 0b1010 XOR 0b0101 = 0b1111 → 4 bits
    assert _hamming_distance(0b1010, 0b0101) == 4


def test_hamming_commutative():
    a, b = 0xDEADBEEF, 0x0BADCAFE
    assert _hamming_distance(a, b) == _hamming_distance(b, a)


# ---------------------------------------------------------------------------
# _phash — format and stability
# ---------------------------------------------------------------------------

def test_phash_returns_16_hex_chars(gradient_png):
    h = _phash(gradient_png)
    assert len(h) == 16
    int(h, 16)  # must be valid hex; raises ValueError otherwise


def test_phash_stable_same_file(gradient_png):
    """Calling _phash twice on the same file must return the same hash."""
    assert _phash(gradient_png) == _phash(gradient_png)


def test_phash_stable_identical_content(gradient_png, tmp_path):
    """A byte-for-byte copy must produce the same pHash."""
    copy = tmp_path / "copy.png"
    shutil.copy2(gradient_png, copy)
    assert _phash(gradient_png) == _phash(copy)


def test_phash_near_duplicate_jpeg(gradient_png, gradient_jpeg):
    """
    PNG and JPEG of the same source image should have Hamming distance < 5.

    JPEG encoding introduces quantisation noise but doesn't change the
    low-frequency DCT structure that pHash captures.
    """
    ha = int(_phash(gradient_png), 16)
    hb = int(_phash(gradient_jpeg), 16)
    assert _hamming_distance(ha, hb) < 5


def test_phash_different_images_far_apart(gradient_png, checkerboard_png):
    """
    Perceptually distinct images should differ by more than the duplicate
    detection threshold (10 bits).
    """
    ha = int(_phash(gradient_png), 16)
    hb = int(_phash(checkerboard_png), 16)
    assert _hamming_distance(ha, hb) > 10


# ---------------------------------------------------------------------------
# _sha256
# ---------------------------------------------------------------------------

def test_sha256_stable(gradient_png):
    assert _sha256(gradient_png) == _sha256(gradient_png)


def test_sha256_differs_for_different_files(gradient_png, checkerboard_png):
    assert _sha256(gradient_png) != _sha256(checkerboard_png)


def test_sha256_returns_64_hex_chars(gradient_png):
    h = _sha256(gradient_png)
    assert len(h) == 64
    int(h, 16)


# ---------------------------------------------------------------------------
# ImageHasher — stateful duplicate detection
# ---------------------------------------------------------------------------

def test_first_image_not_duplicate(gradient_png):
    hasher = ImageHasher()
    result = hasher.process(gradient_png)
    assert not result.is_exact_duplicate
    assert not result.is_near_duplicate
    assert result.duplicate_of is None


def test_exact_duplicate_detected(gradient_png, tmp_path):
    """Two identical files processed in sequence → second is exact duplicate."""
    copy = tmp_path / "copy.png"
    shutil.copy2(gradient_png, copy)

    hasher = ImageHasher()
    first = hasher.process(gradient_png)
    second = hasher.process(copy)

    assert not first.is_exact_duplicate
    assert second.is_exact_duplicate
    assert second.duplicate_of == first.file_hash


def test_near_duplicate_detected(two_near_duplicate_pngs):
    """PNG and its JPEG-roundtripped copy should be flagged as near-duplicates."""
    a, b = two_near_duplicate_pngs
    hasher = ImageHasher()
    first = hasher.process(a)
    second = hasher.process(b)

    assert not first.is_near_duplicate
    # Second should be flagged as exact or near duplicate
    assert second.is_near_duplicate or second.is_exact_duplicate


def test_unique_images_not_flagged(gradient_png, checkerboard_png):
    """Two perceptually distinct images must not be flagged as duplicates."""
    hasher = ImageHasher()
    r1 = hasher.process(gradient_png)
    r2 = hasher.process(checkerboard_png)

    assert not r1.is_exact_duplicate
    assert not r1.is_near_duplicate
    assert not r2.is_exact_duplicate
    assert not r2.is_near_duplicate


def test_hash_result_fields_populated(gradient_png):
    result = ImageHasher().process(gradient_png)
    assert len(result.file_hash) == 64
    assert len(result.phash) == 16


def test_existing_hashes_reused(gradient_png):
    """
    When existing_file_hash and existing_phash are provided, ImageHasher
    must use them verbatim rather than recomputing.
    """
    fake_hash = "a" * 64
    fake_phash = "b" * 16
    result = ImageHasher().process(
        gradient_png,
        existing_file_hash=fake_hash,
        existing_phash=fake_phash,
    )
    assert result.file_hash == fake_hash
    assert result.phash == fake_phash


def test_near_dup_not_registered_as_canonical(two_near_duplicate_pngs):
    """
    A near-duplicate must not be added to the phash registry — it should not
    itself become a canonical reference for future duplicates.
    """
    a, b = two_near_duplicate_pngs
    import shutil
    from pathlib import Path

    hasher = ImageHasher()
    hasher.process(a)
    hasher.process(b)

    # Registry should contain exactly one entry (the canonical)
    assert len(hasher._seen_phashes) == 1
