"""
metadata.py
-----------
ExifTool-based metadata reader/writer for Argus.

All reads and writes go through ExifTool (subprocess). This module never
removes existing tags — it only merges new values into existing ones.

Argus custom fields are written into the XMP namespace under a
custom prefix (requires ExifTool config for the Argus namespace).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from config import (
    EXIFTOOL_BINARY,
    FIELD_FILE_HASH,
    FIELD_PHASH,
    FIELD_IS_DUPLICATE,
    FIELD_AI_REAL,
    FIELD_SUBJECT,
    FIELD_IPTC_KEYWORDS,
    FIELD_DESCRIPTION,
    AGENT_NS,
)

# ExifTool config that registers the Argus XMP namespace.
# Passed explicitly on every call — Windows does not auto-load ~/.exiftool/.
_EXIFTOOL_CFG = str(Path.home() / ".exiftool" / "Argus.cfg")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

class ExifToolError(RuntimeError):
    """Raised when ExifTool exits with a non-zero return code."""
    pass


# ---------------------------------------------------------------------------
# Metadata reader
# ---------------------------------------------------------------------------

def read_metadata(path: Path) -> dict[str, Any]:
    """
    Read all metadata from an image file via ExifTool.

    Returns a flat dict of {FieldName: value} as returned by ExifTool JSON.
    Keys include group prefixes where present, e.g. "XMP:Subject".

    Raises:
        ExifToolError: if ExifTool fails.
        FileNotFoundError: if the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    cmd = [EXIFTOOL_BINARY, "-config", _EXIFTOOL_CFG, "-json", "-a", "-u", "-G1", str(path)]
    result = _run(cmd)
    records = json.loads(result.stdout)

    if not records:
        return {}
    return records[0]   # ExifTool returns a list; one entry per file


def read_metadata_batch(paths: list[Path]) -> list[dict[str, Any]]:
    """
    Read metadata for multiple images in a single ExifTool call.

    Paths are passed via a tempfile argfile to avoid Windows CLI length limits
    (~32 KB cap, hit at ~400 images with typical path lengths).

    Returns a list of raw metadata dicts in the same order as ``paths``.
    ExifTool preserves input order in its JSON output.
    """
    if not paths:
        return []
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", suffix=".args") as f:
        for p in paths:
            f.write(str(p) + "\n")
        argfile = f.name
    try:
        cmd = [EXIFTOOL_BINARY, "-config", _EXIFTOOL_CFG, "-json", "-a", "-u", "-G1", "-@", argfile]
        result = _run(cmd)
    finally:
        os.unlink(argfile)
    return json.loads(result.stdout)


def tags_from_meta(meta: dict[str, Any]) -> list[str]:
    """
    Extract IPTC Keywords + XMP Subject tags from a raw ExifTool metadata dict.

    Pure function — no subprocess. Used by the pipeline to avoid a second
    ExifTool call when the meta dict has already been fetched.
    """
    tags: set[str] = set()

    subject = meta.get(FIELD_SUBJECT, [])
    if isinstance(subject, str):
        subject = [subject]
    tags.update(t.strip() for t in subject if t.strip())

    keywords = meta.get(FIELD_IPTC_KEYWORDS, [])
    if isinstance(keywords, str):
        keywords = [keywords]
    tags.update(k.strip() for k in keywords if k.strip())

    return sorted(tags)


def agent_fields_from_meta(meta: dict[str, Any]) -> dict[str, Optional[str]]:
    """
    Extract Argus-specific fields from a raw ExifTool metadata dict.

    Pure function — no subprocess. Returns keys: file_hash, phash,
    is_duplicate, ai_real. Values are None if not yet written.
    """
    return {
        "file_hash": meta.get(FIELD_FILE_HASH),
        "phash": meta.get(FIELD_PHASH),
        "is_duplicate": meta.get(FIELD_IS_DUPLICATE),
        "ai_real": meta.get(FIELD_AI_REAL),
    }


def read_existing_tags(path: Path) -> list[str]:
    """
    Extract existing IPTC Keywords + XMP Subject tags from an image.

    Returns a deduplicated, sorted list of tag strings.
    """
    return tags_from_meta(read_metadata(path))


def read_agent_fields(path: Path) -> dict[str, Optional[str]]:
    """
    Read Argus-specific fields from metadata.

    Returns a dict with keys: file_hash, phash, is_duplicate, ai_real.
    Values are None if not yet written.
    """
    return agent_fields_from_meta(read_metadata(path))


# ---------------------------------------------------------------------------
# Metadata writer
# ---------------------------------------------------------------------------

def write_metadata(
    path: Path,
    *,
    new_tags: Optional[list[str]] = None,
    description: Optional[str] = None,
    file_hash: Optional[str] = None,
    phash: Optional[str] = None,
    is_duplicate: Optional[bool] = None,
    ai_real: Optional[str] = None,
    dry_run: bool = False,
) -> list[str]:
    """
    Write metadata to an image file using ExifTool.

    This is a NONDESTRUCTIVE merge:
      - Tags in ``new_tags`` are ADDED to existing XMP:Subject and IPTC:Keywords.
      - No existing tags are removed.
      - Argus fields overwrite their own previous values (idempotent).

    Args:
        path:          Target image file.
        new_tags:      Tags to merge into the existing tag set.
        description:   Free-form image description written to XMP:Description.
        file_hash:     SHA-256 hex digest.
        phash:         Perceptual hash hex string.
        is_duplicate:  True/False duplicate flag.
        ai_real:       "ai-generated" or "photo" classification label.
        dry_run:       If True, build and return the command without executing.

    Returns:
        The ExifTool command-line args list (useful for dry-run logging).

    Raises:
        ExifToolError: if ExifTool exits with an error.
    """
    args = _build_write_args(
        path,
        new_tags=new_tags,
        description=description,
        file_hash=file_hash,
        phash=phash,
        is_duplicate=is_duplicate,
        ai_real=ai_real,
    )

    if dry_run:
        return args

    cmd = [EXIFTOOL_BINARY, "-config", _EXIFTOOL_CFG] + args
    _run(cmd)
    return args


def merge_tags(existing: list[str], additions: list[str]) -> list[str]:
    """
    Return the union of existing and new tags, deduped and sorted.

    No tag is ever removed. This function is pure (no I/O).
    """
    merged = set(existing) | set(additions)
    return sorted(merged)


# ---------------------------------------------------------------------------
# ExifTool config (Argus namespace)
# ---------------------------------------------------------------------------

EXIFTOOL_CONFIG_CONTENT = '''\
# ExifTool config file for the Argus custom XMP namespace.
# Save as ~/.exiftool/Argus.cfg or pass via -config flag.

%Image::ExifTool::UserDefined = (
    'Image::ExifTool::XMP::Main' => {
        Argus => {
            SubDirectory => {
                TagTable => 'Image::ExifTool::UserDefined::Argus',
            },
        },
    },
);

%Image::ExifTool::UserDefined::Argus = (
    GROUPS      => { 0 => 'XMP', 1 => 'XMP-Argus', 2 => 'Image' },
    NAMESPACE   => { 'Argus' => 'http://ns.argus.local/1.0/' },
    WRITABLE    => 'string',
    FileHash    => { },
    pHash       => { },
    IsDuplicate => { Writable => 'boolean' },
    AIReal      => { },
);

1;
'''


def write_exiftool_config(dest: Path) -> None:
    """
    Write the ExifTool config file that registers the Argus XMP namespace.

    Call this once during setup. ``dest`` should be a .cfg file path.
    """
    dest.write_text(EXIFTOOL_CONFIG_CONTENT, encoding="utf-8")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_tag(t: str) -> str:
    """Validate a tag value before embedding it in an ExifTool argument.

    Tags beginning with '-' would be interpreted as ExifTool flags, and
    control characters can break the argument parser. Raises ValueError
    for any unsafe value.
    """
    t = t.strip()
    if not t or t.startswith("-") or any(c in t for c in "\r\n\0"):
        raise ValueError(f"Unsafe tag value: {t!r}")
    return t


def _build_write_args(
    path: Path,
    *,
    new_tags: Optional[list[str]],
    description: Optional[str],
    file_hash: Optional[str],
    phash: Optional[str],
    is_duplicate: Optional[bool],
    ai_real: Optional[str],
) -> list[str]:
    """
    Build the ExifTool argument list for a metadata write.

    Tags are added (not replaced) using ExifTool's += operator.
    Argus fields use direct assignment (=) for idempotency.
    """
    args: list[str] = []

    # Add new tags to XMP:Subject and IPTC:Keywords (append, don't replace)
    if new_tags:
        for tag in new_tags:
            safe = _safe_tag(tag)
            args += [f"-XMP:Subject+={safe}", f"-IPTC:Keywords+={safe}"]

    # Description overwrites previous value (agent-owned field)
    if description:
        args.append(f"-{FIELD_DESCRIPTION}={description}")

    # Write Argus fields (overwrite / create)
    if file_hash is not None:
        args.append(f"-{FIELD_FILE_HASH}={file_hash}")
    if phash is not None:
        args.append(f"-{FIELD_PHASH}={phash}")
    if is_duplicate is not None:
        args.append(f"-{FIELD_IS_DUPLICATE}={'true' if is_duplicate else 'false'}")
    if ai_real is not None:
        args.append(f"-{FIELD_AI_REAL}={ai_real}")

    # Safety flags: don't backup, overwrite original
    args += ["-overwrite_original", str(path)]

    return args


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    """
    Run an ExifTool command and return the CompletedProcess.

    Raises ExifToolError on non-zero exit.
    """
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ExifToolError(
            f"ExifTool error (exit {result.returncode}):\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stderr: {result.stderr.strip()}"
        )
    return result
