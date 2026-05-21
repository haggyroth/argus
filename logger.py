"""
logger.py
---------
Structured logging for Argus.

Each processed image emits a LogEntry capturing before/after state.
In dry-run mode, entries are printed but no files are changed.
"""

from __future__ import annotations

import io
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Structured Log Entry
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    """Captures the full before/after state for one processed image."""

    # File identity
    original_path: Path
    new_path: Optional[Path] = None

    # Hashes
    file_hash: Optional[str] = None
    phash: Optional[str] = None

    # Tags
    existing_tags: list[str] = field(default_factory=list)
    added_tags: list[str] = field(default_factory=list)
    final_tags: list[str] = field(default_factory=list)

    # LLM-generated content
    description: Optional[str] = None

    # Classification
    ai_real_label: Optional[str] = None
    ai_real_confidence: Optional[float] = None

    # Duplicate status
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None   # hash of the canonical file

    # Outcome
    dry_run: bool = False
    skipped: bool = False   # True when FileHash already present and --force not set
    error: Optional[str] = None

    # Timestamp
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def summary(self) -> str:
        """Human-readable one-entry summary for console output."""
        lines = []
        status = "[DRY RUN] " if self.dry_run else ""
        error_marker = " ⚠ ERROR" if self.error else ""

        skip_marker = " [skipped]" if self.skipped else ""
        lines.append(f"\n{'-'*60}")
        lines.append(f"{status}[img] {self.original_path.name}{skip_marker}{error_marker}")

        if self.new_path and self.new_path != self.original_path:
            lines.append(f"  rename : {self.original_path.name} → {self.new_path.name}")
        else:
            lines.append(f"  rename : (unchanged)")

        lines.append(f"  hash   : {self.file_hash or '—'}")
        lines.append(f"  phash  : {self.phash or '—'}")

        dup = f"YES (duplicate of {self.duplicate_of})" if self.is_duplicate else "no"
        lines.append(f"  dup    : {dup}")

        conf = f" ({self.ai_real_confidence:.2f})" if self.ai_real_confidence else ""
        lines.append(f"  ai/real: {self.ai_real_label or '—'}{conf}")

        lines.append(f"  tags+  : {self.added_tags or '(none)'}")
        lines.append(f"  tags   : {self.final_tags}")
        if self.description:
            lines.append(f"  desc   : {self.description}")

        if self.error:
            lines.append(f"  error  : {self.error}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent Logger
# ---------------------------------------------------------------------------

class AgentLogger:
    """
    Collects LogEntry objects throughout a run and writes them to console
    and optionally to a log file.
    """

    def __init__(self, dry_run: bool = False, log_file: Optional[Path] = None):
        self.dry_run = dry_run
        self.entries: list[LogEntry] = []

        # Ensure stdout can handle any unicode the LLM generates
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")

        # Standard Python logger for low-level debug messages
        self._log = logging.getLogger("argus")
        self._log.setLevel(logging.DEBUG)

        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(levelname)s  %(message)s"))
        self._log.addHandler(handler)

        if log_file:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s"))
            self._log.addHandler(fh)

    # ------------------------------------------------------------------
    # Entry tracking
    # ------------------------------------------------------------------

    def record(self, entry: LogEntry) -> None:
        """Store a completed LogEntry and print its summary."""
        entry.dry_run = self.dry_run
        self.entries.append(entry)
        print(entry.summary())

    def debug(self, msg: str) -> None:
        self._log.debug(msg)

    def info(self, msg: str) -> None:
        self._log.info(msg)

    def warning(self, msg: str) -> None:
        self._log.warning(msg)

    def error(self, msg: str) -> None:
        self._log.error(msg)

    # ------------------------------------------------------------------
    # Run summary
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        """Print aggregate stats at the end of a run."""
        total = len(self.entries)
        skipped = sum(1 for e in self.entries if e.skipped)
        processed = total - skipped
        renamed = sum(
            1 for e in self.entries
            if e.new_path and e.new_path != e.original_path
        )
        duplicates = sum(1 for e in self.entries if e.is_duplicate)
        ai_gen = sum(1 for e in self.entries if e.ai_real_label == "ai-generated")
        errors = sum(1 for e in self.entries if e.error)

        print(f"\n{'='*60}")
        print(f"  {'[DRY RUN] ' if self.dry_run else ''}Run complete")
        print(f"  Images found     : {total}")
        print(f"  Processed        : {processed}")
        print(f"  Skipped (cached) : {skipped}")
        print(f"  Renamed          : {renamed}")
        print(f"  Duplicates found : {duplicates}")
        print(f"  AI-generated     : {ai_gen}")
        print(f"  Errors           : {errors}")
        print(f"{'='*60}\n")
