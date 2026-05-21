"""
tools.py
--------
Tool implementations for the Argus chat agent (Phase 4).

Each tool is a plain Python function that wraps existing pipeline/metadata/
scanner modules and returns a JSON-serialisable dict. The TOOL_SCHEMAS list
contains OpenAI-compatible function definitions that vision_llm.py passes to
Qwen when it needs to act.

Confirmation policy (enforced by chat.py, not here):
  - Read-only tools (scan, search, summarize, show_duplicates): no confirmation
  - Single-file writes (write_tags, write_description): execute immediately
  - rename_image: always confirm — destructive
  - process_images: confirm when len(paths) > CONFIRM_THRESHOLD — batch

The module holds a lazy shared Pipeline so CLIP is loaded once per process.
Call set_pipeline(warm_pipeline) from chat.py after warmup to share it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Any, Optional

from config import (
    CONFIRM_THRESHOLD,
    FIELD_AI_REAL,
    FIELD_DESCRIPTION,
    FIELD_FILE_HASH,
    FIELD_IS_DUPLICATE,
    FIELD_IPTC_KEYWORDS,
    FIELD_PHASH,
    FIELD_SUBJECT,
    PHASH_HAMMING_THRESHOLD,
)
from hasher import _hamming_distance
from metadata import (
    merge_tags,
    read_existing_tags,
    read_metadata_batch,
    write_metadata,
)
from pipeline import Pipeline
from scanner import FileScanner, ImageFile, normalize_folder_name


# ---------------------------------------------------------------------------
# Shared pipeline (injected by chat.py after warmup)
# ---------------------------------------------------------------------------

_pipeline: Optional[Pipeline] = None


def set_pipeline(pipeline: Pipeline) -> None:
    """Inject a warm Pipeline so process_images reuses the loaded CLIP model."""
    global _pipeline
    _pipeline = pipeline


def _get_pipeline(dry_run: bool) -> Pipeline:
    global _pipeline
    if _pipeline is not None:
        _pipeline.dry_run = dry_run
        return _pipeline
    p = Pipeline(dry_run=dry_run)
    p.warm_up()
    _pipeline = p
    return p


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _image_summary(meta: dict) -> dict:
    """
    Distil a raw ExifTool metadata dict into the compact summary format
    returned by scan_library and search_images.
    """
    subject = meta.get(FIELD_SUBJECT, [])
    keywords = meta.get(FIELD_IPTC_KEYWORDS, [])
    if isinstance(subject, str):
        subject = [subject]
    if isinstance(keywords, str):
        keywords = [keywords]
    tags = sorted(set(subject) | set(keywords))

    desc = meta.get(FIELD_DESCRIPTION) or meta.get("XMP:Description") or None

    is_dup_raw = meta.get(FIELD_IS_DUPLICATE)
    is_dup = str(is_dup_raw).lower() == "true" if is_dup_raw is not None else False

    return {
        "path": meta.get("SourceFile", ""),
        "filename": Path(meta.get("SourceFile", "")).name,
        "tags": tags,
        "description": desc,
        "file_hash": meta.get(FIELD_FILE_HASH),
        "phash": meta.get(FIELD_PHASH),
        "ai_real": meta.get(FIELD_AI_REAL),
        "is_duplicate": is_dup,
    }


def _scan_to_summaries(path: str) -> list[dict]:
    """Walk a directory and return a list of image summary dicts."""
    root = Path(path)
    scanner = FileScanner(roots=[root])
    paths = [img.path for img in scanner.scan()]
    if not paths:
        return []
    records = read_metadata_batch(paths)
    return [_image_summary(r) for r in records]


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------

def scan_library(path: str) -> dict:
    """
    Walk a directory recursively and return metadata for every image found.
    """
    summaries = _scan_to_summaries(path)
    return {"images": summaries, "total": len(summaries)}


def search_images(
    path: str,
    tags: Optional[list[str]] = None,
    ai_real: Optional[str] = None,
    is_duplicate: Optional[bool] = None,
    description_contains: Optional[str] = None,
) -> dict:
    """
    Filter images in a library by one or more criteria.

    tag matching: ALL specified tags must be present (AND logic).
    description_contains: case-insensitive substring match.
    """
    summaries = _scan_to_summaries(path)

    results = []
    for s in summaries:
        if tags:
            image_tags = set(s["tags"])
            if not all(t.lower() in {x.lower() for x in image_tags} for t in tags):
                continue
        if ai_real is not None and s.get("ai_real") != ai_real:
            continue
        if is_duplicate is not None and s.get("is_duplicate") != is_duplicate:
            continue
        if description_contains:
            desc = (s.get("description") or "").lower()
            if description_contains.lower() not in desc:
                continue
        results.append(s)

    return {"images": results, "total": len(results), "filtered_from": len(summaries)}


def process_images(paths: list[str], dry_run: bool = True) -> dict:
    """
    Run the full Argus pipeline (CLIP + Qwen tagging, hashing, rename) on a
    specific list of image paths.

    If any element of ``paths`` is a directory, it is automatically expanded
    to all supported image files within it (non-recursive for a single dir
    entry; use scan_library first for deep trees).

    Always defaults to dry_run=True — the confirmation gate in chat.py
    will set dry_run=False only after explicit user approval.
    """
    from config import SUPPORTED_EXTENSIONS

    # Expand any directory entries into their constituent image files
    expanded: list[Path] = []
    for path_str in paths:
        p = Path(path_str)
        if p.is_dir():
            expanded.extend(
                sorted(
                    f for f in p.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                )
            )
        else:
            expanded.append(p)

    pipeline = _get_pipeline(dry_run=dry_run)
    results = []

    # Assign sequential numbers per directory, matching what FileScanner does
    from collections import defaultdict
    seq_counters: dict = defaultdict(int)

    for p in expanded:
        seq_counters[p.parent] += 1
        # Build a minimal ImageFile — metadata stage reads the rest from disk
        img = ImageFile(
            path=p,
            folder_name=normalize_folder_name(p.parent.name),
            sequence_number=seq_counters[p.parent],
        )
        entry = pipeline.process(img)
        results.append({
            "path": str(entry.original_path),
            "new_path": str(entry.new_path) if entry.new_path else None,
            "added_tags": entry.added_tags,
            "description": entry.description,
            "ai_real": entry.ai_real_label,
            "is_duplicate": entry.is_duplicate,
            "skipped": entry.skipped,
            "error": entry.error,
        })

    errors = sum(1 for r in results if r["error"])
    return {
        "results": results,
        "dry_run": dry_run,
        "processed": len(results),
        "errors": errors,
    }


def write_tags(path: str, add_tags: list[str]) -> dict:
    """
    Additively write tags to a single image (existing tags are never removed).
    """
    p = Path(path)
    existing = read_existing_tags(p)
    write_metadata(p, new_tags=add_tags)
    final = merge_tags(existing, add_tags)
    return {
        "path": path,
        "added_tags": add_tags,
        "final_tags": final,
    }


def write_description(path: str, description: str) -> dict:
    """
    Write (or overwrite) the XMP:Description field on a single image.
    """
    write_metadata(Path(path), description=description)
    return {"path": path, "description": description}


def rename_image(path: str, new_name: str) -> dict:
    """
    Rename a single image file to new_name (filename only, no path).

    Checks for collisions before moving. The file stays in its current
    directory. new_name must include the extension.
    """
    import os as _os
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    # Reject empty, dot-only, and any name that contains path separators
    # or resolves outside the source directory (e.g. "..").
    if not new_name or _os.path.basename(new_name) != new_name or new_name in (".", ".."):
        raise ValueError("new_name must be a plain filename with no path separators.")

    dst = src.parent / new_name
    if dst.resolve().parent != src.parent.resolve():
        raise ValueError("Rename would escape the source directory.")

    if dst.exists() and dst != src:
        raise FileExistsError(f"Target already exists: {dst}")

    src.rename(dst)
    return {"old_path": path, "new_path": str(dst)}


def show_duplicates(path: str) -> dict:
    """
    Find duplicate image groups in a library by comparing stored pHash values.

    Reads Argus:PHash and Argus:FileHash from metadata (written by a prior
    pipeline run). Groups images by exact SHA-256 match first, then by
    perceptual Hamming distance for near-duplicates.
    """
    summaries = _scan_to_summaries(path)

    # Exact duplicates: group by file_hash
    hash_groups: dict[str, list[dict]] = {}
    no_hash: list[dict] = []
    for s in summaries:
        fh = s.get("file_hash")
        if fh:
            hash_groups.setdefault(fh, []).append(s)
        else:
            no_hash.append(s)

    groups: list[dict] = []

    # Exact duplicate groups (same SHA-256)
    for fh, members in hash_groups.items():
        if len(members) > 1:
            canonical = members[0]["path"]
            dupes = [m["path"] for m in members[1:]]
            groups.append({"canonical": canonical, "duplicates": dupes, "type": "exact"})

    # Near-duplicate detection among canonical images (one per hash group).
    # Uses a running "seen" list: each new image joins the first seen cluster
    # it is within Hamming threshold of, or starts a new cluster.
    canonicals = [members[0] for members in hash_groups.values() if members]
    seen_phash_entries: list[tuple[int, dict]] = []   # (phash_int, anchor_img)
    near_groups: list[dict] = []

    for img in canonicals:
        ph = img.get("phash")
        if not ph:
            continue
        try:
            ph_int = int(ph, 16)
        except ValueError:
            continue

        anchor = None
        for seen_int, seen_img in seen_phash_entries:
            if _hamming_distance(ph_int, seen_int) <= PHASH_HAMMING_THRESHOLD:
                anchor = seen_img
                break

        if anchor is None:
            seen_phash_entries.append((ph_int, img))
        else:
            for g in near_groups:
                if g["canonical"] == anchor["path"]:
                    g["duplicates"].append(img["path"])
                    break
            else:
                near_groups.append({
                    "canonical": anchor["path"],
                    "duplicates": [img["path"]],
                    "type": "near",
                })

    groups.extend(near_groups)

    total_dupes = sum(len(g["duplicates"]) for g in groups)
    return {
        "groups": groups,
        "total_groups": len(groups),
        "total_duplicates": total_dupes,
        "unprocessed": len(no_hash),
    }


def summarize_library(path: str) -> dict:
    """
    Return aggregate statistics for a photo library directory.
    """
    summaries = _scan_to_summaries(path)
    total = len(summaries)
    if total == 0:
        return {"total": 0, "path": path}

    tagged = sum(1 for s in summaries if s["tags"])
    with_desc = sum(1 for s in summaries if s.get("description"))
    ai_gen = sum(1 for s in summaries if s.get("ai_real") == "ai-generated")
    real = sum(1 for s in summaries if s.get("ai_real") == "photo")
    dupes = sum(1 for s in summaries if s.get("is_duplicate"))
    processed = sum(1 for s in summaries if s.get("file_hash"))

    try:
        total_bytes = sum(
            Path(s["path"]).stat().st_size
            for s in summaries
            if Path(s["path"]).exists()
        )
        size_mb = round(total_bytes / (1024 * 1024), 1)
    except Exception:
        size_mb = None

    return {
        "path": path,
        "total": total,
        "processed_by_argus": processed,
        "unprocessed": total - processed,
        "tagged": tagged,
        "untagged": total - tagged,
        "with_description": with_desc,
        "ai_generated": ai_gen,
        "real_photos": real,
        "unclassified": total - ai_gen - real,
        "duplicates": dupes,
        "total_size_mb": size_mb,
    }


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

#: Maps tool name → callable. Used by chat.py to dispatch tool calls.
TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "scan_library": scan_library,
    "search_images": search_images,
    "process_images": process_images,
    "write_tags": write_tags,
    "write_description": write_description,
    "rename_image": rename_image,
    "show_duplicates": show_duplicates,
    "summarize_library": summarize_library,
}

#: Tools that require user confirmation before execution (checked by chat.py).
TOOL_REQUIRES_CONFIRMATION: set[str] = {
    "rename_image",    # always — destructive
    "process_images",  # when len(paths) > CONFIRM_THRESHOLD
}


def dispatch(name: str, arguments: dict) -> str:
    """
    Execute a tool by name and return its result as a JSON string.

    This is what chat.py calls after receiving a ToolCall from the LLM.
    Errors are caught and returned as {"error": "..."} so the LLM can
    report them rather than crashing the conversation loop.
    """
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name!r}"})
    try:
        result = fn(**arguments)
        return json.dumps(result, default=str)
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


# ---------------------------------------------------------------------------
# OpenAI-compatible tool schemas
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "scan_library",
            "description": (
                "Walk a directory recursively and return a summary of every image found, "
                "including existing tags, descriptions, and Argus metadata fields. "
                "Use this to get an overview of what's in a library."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the photo library directory.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_images",
            "description": (
                "Filter images in a library by tags, ai_real classification, "
                "duplicate status, or description content. All specified filters "
                "are combined with AND logic. Returns matching images with their metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the photo library directory.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "All of these tags must be present on matching images.",
                    },
                    "ai_real": {
                        "type": "string",
                        "enum": ["photo", "ai-generated"],
                        "description": "Filter by AI/real classification.",
                    },
                    "is_duplicate": {
                        "type": "boolean",
                        "description": "If true, return only duplicate images; if false, return only non-duplicates.",
                    },
                    "description_contains": {
                        "type": "string",
                        "description": "Case-insensitive substring to search for in image descriptions.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "process_images",
            "description": (
                "Run the full Argus pipeline (CLIP scoring, Qwen tagging, hashing, rename) "
                "on a specific list of image paths. Defaults to dry_run=true — "
                "always propose changes first before executing with dry_run=false."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of image file paths or directory paths to process. "
                            "Directories are automatically expanded to all image files inside them."
                        ),
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "If true, show proposed changes without writing anything. Default true.",
                    },
                },
                "required": ["paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_tags",
            "description": (
                "Additively write tags to a single image. "
                "Existing tags are never removed — new tags are merged in."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the image file.",
                    },
                    "add_tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tags to add. Use lowercase, hyphens for multi-word terms.",
                    },
                },
                "required": ["path", "add_tags"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_description",
            "description": "Write or overwrite the XMP:Description field on a single image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the image file.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Factual one-to-two sentence description of the image.",
                    },
                },
                "required": ["path", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rename_image",
            "description": (
                "Rename a single image file to a new filename (in the same directory). "
                "Always requires user confirmation before executing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the image file.",
                    },
                    "new_name": {
                        "type": "string",
                        "description": "New filename including extension, e.g. 'beach_sunset_001.jpg'.",
                    },
                },
                "required": ["path", "new_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_duplicates",
            "description": (
                "Find exact and near-duplicate image groups in a library. "
                "Requires images to have been processed by Argus first (needs stored hashes)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the photo library directory.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_library",
            "description": (
                "Return aggregate statistics for a photo library: total images, "
                "how many are tagged, how many are AI-generated, duplicates, "
                "unprocessed, total size, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the photo library directory.",
                    }
                },
                "required": ["path"],
            },
        },
    },
]
