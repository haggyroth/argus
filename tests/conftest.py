"""
Shared fixtures for the Argus test suite.

Image fixtures use Pillow to generate small synthetic images so tests
don't depend on external files and run without GPU hardware.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Image factories
# ---------------------------------------------------------------------------

def _gradient_image(width: int = 64, height: int = 64) -> Image.Image:
    """
    RGB image with a horizontal brightness gradient.
    Deterministic and pHash-stable — not a uniform color (which can
    produce degenerate DCT outputs).
    """
    data = np.zeros((height, width, 3), dtype=np.uint8)
    for x in range(width):
        v = int(x / width * 255)
        data[:, x, :] = v
    return Image.fromarray(data, "RGB")


def _checkerboard_image(width: int = 64, height: int = 64, tile: int = 8) -> Image.Image:
    """Black-and-white checkerboard — perceptually distinct from the gradient."""
    data = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if ((x // tile) + (y // tile)) % 2 == 0:
                data[y, x, :] = 255
    return Image.fromarray(data, "RGB")


# ---------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def gradient_png(tmp_path: Path) -> Path:
    """A small gradient image saved as PNG."""
    p = tmp_path / "gradient.png"
    _gradient_image().save(p, format="PNG")
    return p


@pytest.fixture()
def gradient_jpeg(tmp_path: Path) -> Path:
    """The same gradient image saved as JPEG (introduces slight artifacts)."""
    p = tmp_path / "gradient.jpg"
    _gradient_image().save(p, format="JPEG", quality=95)
    return p


@pytest.fixture()
def checkerboard_png(tmp_path: Path) -> Path:
    """A checkerboard image perceptually distinct from the gradient."""
    p = tmp_path / "checkerboard.png"
    _checkerboard_image().save(p, format="PNG")
    return p


@pytest.fixture()
def two_near_duplicate_pngs(tmp_path: Path) -> tuple[Path, Path]:
    """
    Two PNG files that are near-duplicates.
    Same base image, one saved as PNG (lossless), one re-saved through JPEG
    at quality=85 and then back to PNG — introduces quantisation noise without
    visually changing the image.
    """
    base = _gradient_image()

    # Canonical lossless copy
    a = tmp_path / "near_a.png"
    base.save(a, format="PNG")

    # Lossy round-trip → slight pixel noise, same perceptual content
    jpeg_tmp = tmp_path / "_tmp.jpg"
    base.save(jpeg_tmp, format="JPEG", quality=85)
    b = tmp_path / "near_b.png"
    Image.open(jpeg_tmp).save(b, format="PNG")
    jpeg_tmp.unlink()

    return a, b


@pytest.fixture()
def real_image(tmp_path: Path) -> Path:
    """Copy one of the smoke-test images into tmp_path for read-only use."""
    src = Path(__file__).parent.parent / "test_folder_sm_g" / "test_folder_sm_g_001.jpg"
    if not src.exists():
        pytest.skip("test_folder_sm_g not present")
    dst = tmp_path / src.name
    shutil.copy2(src, dst)
    return dst


# ---------------------------------------------------------------------------
# ExifTool availability guard
# ---------------------------------------------------------------------------

def _exiftool_available() -> bool:
    try:
        r = subprocess.run(["exiftool", "-ver"], capture_output=True, timeout=5)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


requires_exiftool = pytest.mark.skipif(
    not _exiftool_available(),
    reason="exiftool not found on PATH",
)
