"""
pipeline.py
-----------
Orchestrates the full per-image processing pipeline.

Stage order (per image):
  1. Read existing metadata (tags, hashes, labels)
  2. Hash (SHA-256 + pHash) — skip if already stored
  3. Duplicate check
  4a. CLIP scoring — raw cosine scores for vocabulary
  4b. LLM enrichment (Qwen) — refined tags, description, ai/real
      Falls back to CLIP-only tags if LM Studio is unavailable
  5. Tag merging (nondestructive union)
  6. Metadata write (tags + description + agent fields)
  7. Rename (only after successful metadata write)

All stages are wrapped in try/except so one bad image never aborts the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from clip_tagger import CLIPTagger, get_tags
from config import TAG_DUPLICATE
from hasher import ImageHasher, HashResult
from logger import AgentLogger, LogEntry
from metadata import (
    read_metadata, tags_from_meta, agent_fields_from_meta,
    read_existing_tags, read_agent_fields,
    write_metadata, merge_tags,
)
from renamer import FileRenamer
from scanner import ImageFile
from vision_llm import VisionLLM, LLMUnavailableError, LLMResult


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    """
    Processes a stream of ImageFile objects through all agent stages.

    Instantiate once per run, sharing state (hasher registry, renamer
    collision map) across all images.

    Usage::

        pipeline = Pipeline(dry_run=False)
        pipeline.warm_up()
        for image in scanner.scan():
            pipeline.process(image)
        pipeline.logger.print_summary()
    """

    def __init__(
        self,
        dry_run: bool = False,
        force: bool = False,
        log_file: Optional[Path] = None,
    ):
        self.dry_run = dry_run
        self.force = force
        self.hasher = ImageHasher()
        self.tagger = CLIPTagger()
        self.llm = VisionLLM()
        self.llm_available = True
        self.renamer = FileRenamer()
        self.logger = AgentLogger(dry_run=dry_run, log_file=log_file)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def warm_up(self) -> None:
        """
        Preload CLIP and verify LM Studio connectivity.

        Sets self.llm_available = False if LM Studio is unreachable so the
        pipeline degrades to CLIP-only mode rather than failing per-image.
        """
        self.logger.info("Loading CLIP model...")
        self.tagger.warm_up()
        self.logger.info("CLIP model ready.")

        self.logger.info("Checking LM Studio connection...")
        if self.llm.health_check():
            self.logger.info("LM Studio connected.")
        else:
            self.llm_available = False
            self.logger.warning(
                "LM Studio unreachable — running in CLIP-only fallback mode. "
                "Start LM Studio and load the model to enable Qwen enrichment."
            )

    def process(self, image_file: ImageFile) -> LogEntry:
        """
        Run all pipeline stages on a single ImageFile.

        Always returns a LogEntry, even on error (the error field is set).
        Never raises — all exceptions are caught and recorded.
        """
        entry = LogEntry(original_path=image_file.path)

        try:
            self._stage_read_metadata(image_file, entry)

            if self._already_processed(image_file):
                entry.skipped = True
                self._stage_rename(image_file, entry)
            else:
                self._stage_hash(image_file, entry)
                self._stage_clip_score(image_file, entry)
                self._stage_llm_enrich(image_file, entry)
                self._stage_build_tags(image_file, entry)
                self._stage_write_metadata(image_file, entry)
                self._stage_rename(image_file, entry)
        except Exception as exc:
            entry.error = f"{type(exc).__name__}: {exc}"
            self.logger.error(f"Failed on {image_file.path}: {exc}")

        self.logger.record(entry)
        return entry

    # ------------------------------------------------------------------
    # Resume guard
    # ------------------------------------------------------------------

    def _already_processed(self, image_file: ImageFile) -> bool:
        """
        Return True if this image can be safely skipped.

        An image is considered fully processed when Argus:FileHash is
        already written to its metadata — meaning a previous run completed
        all stages successfully. Skipping avoids redundant inference and
        prevents tag accumulation across reruns.

        Overridden by self.force = True (--force flag).
        """
        if self.force:
            return False
        return bool(image_file.existing_file_hash)

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    def _stage_read_metadata(self, image_file: ImageFile, entry: LogEntry) -> None:
        """Stage 1: Read existing tags and agent fields from metadata.

        Calls ExifTool exactly once per image and splits the result into
        tags and agent fields via pure helpers — avoids a second subprocess.
        """
        meta = read_metadata(image_file.path)
        existing_tags = tags_from_meta(meta)
        agent_fields = agent_fields_from_meta(meta)

        image_file.existing_tags = existing_tags
        image_file.existing_file_hash = agent_fields.get("file_hash")
        image_file.existing_phash = agent_fields.get("phash")
        image_file.already_classified = bool(agent_fields.get("ai_real"))

        entry.existing_tags = existing_tags

    def _stage_hash(self, image_file: ImageFile, entry: LogEntry) -> None:
        """Stage 2 & 3: Compute hashes and detect duplicates."""
        result: HashResult = self.hasher.process(
            image_file.path,
            existing_file_hash=image_file.existing_file_hash,
            existing_phash=image_file.existing_phash,
        )
        entry.file_hash = result.file_hash
        entry.phash = result.phash
        entry.is_duplicate = result.is_exact_duplicate or result.is_near_duplicate
        entry.duplicate_of = result.duplicate_of

        image_file._hash_result = result  # type: ignore[attr-defined]

    def _stage_clip_score(self, image_file: ImageFile, entry: LogEntry) -> None:
        """
        Stage 4a: Run CLIP and store raw vocabulary scores.

        Skipped for exact duplicates — reuses scores from the canonical file
        by leaving _clip_scores empty (Stage 4b will also skip).
        """
        hash_result: HashResult = image_file._hash_result  # type: ignore[attr-defined]

        if hash_result.is_exact_duplicate:
            image_file._clip_scores = {}              # type: ignore[attr-defined]
            image_file._clip_ai_real = None           # type: ignore[attr-defined]
            image_file._clip_ai_confidence = None     # type: ignore[attr-defined]
            return

        score_result = self.tagger.process(image_file.path)
        image_file._clip_scores = score_result.scores          # type: ignore[attr-defined]
        image_file._clip_ai_real = score_result.ai_real_label  # type: ignore[attr-defined]
        image_file._clip_ai_confidence = score_result.ai_real_confidence  # type: ignore[attr-defined]

    def _stage_llm_enrich(self, image_file: ImageFile, entry: LogEntry) -> None:
        """
        Stage 4b: Send image + CLIP scores to Qwen for refined tags and description.

        Skipped for exact duplicates and when LM Studio is unavailable.
        On LLMUnavailableError, disables LLM for the rest of the run to avoid
        per-image latency from repeated connection failures.
        """
        hash_result: HashResult = image_file._hash_result  # type: ignore[attr-defined]
        clip_scores: dict = getattr(image_file, "_clip_scores", {})

        if hash_result.is_exact_duplicate or not self.llm_available or not clip_scores:
            image_file._llm_result = None  # type: ignore[attr-defined]
            return

        try:
            result: LLMResult = self.llm.process(image_file.path, clip_scores)
            image_file._llm_result = result  # type: ignore[attr-defined]
        except LLMUnavailableError as exc:
            self.llm_available = False
            self.logger.warning(
                f"LM Studio went away ({exc}) — switching to CLIP-only mode for remaining images."
            )
            image_file._llm_result = None  # type: ignore[attr-defined]
        except Exception as exc:
            self.logger.warning(f"LLM failed on {image_file.path.name}: {exc} — using CLIP fallback.")
            image_file._llm_result = None  # type: ignore[attr-defined]

    def _stage_build_tags(self, image_file: ImageFile, entry: LogEntry) -> None:
        """
        Stage 5: Assemble the full merged tag set from LLM or CLIP fallback.

        Tag sources (in priority order):
          - LLM refined_tags (when Qwen is available)
          - CLIP get_tags() fallback (when Qwen is unavailable)
          - Folder name
          - AI/real label
          - Duplicate tag
        """
        llm_result: Optional[LLMResult] = getattr(image_file, "_llm_result", None)
        clip_scores: dict = getattr(image_file, "_clip_scores", {})

        additions: list[str] = [image_file.folder_name]

        if llm_result:
            additions.extend(llm_result.refined_tags)
            ai_label = llm_result.ai_real
            entry.description = llm_result.description
            entry.ai_real_confidence = None  # Qwen does not return a probability
        else:
            # CLIP-only fallback
            additions.extend(get_tags(clip_scores))
            ai_label = getattr(image_file, "_clip_ai_real", None)
            entry.ai_real_confidence = getattr(image_file, "_clip_ai_confidence", None)

        if ai_label:
            additions.append(ai_label)
        if entry.is_duplicate:
            additions.append(TAG_DUPLICATE)

        entry.ai_real_label = ai_label

        final_tags = merge_tags(image_file.existing_tags, additions)
        new_only = [t for t in additions if t not in set(image_file.existing_tags)]

        entry.added_tags = new_only
        entry.final_tags = final_tags

        image_file._new_tags = new_only        # type: ignore[attr-defined]
        image_file._final_tags = final_tags    # type: ignore[attr-defined]

    def _stage_write_metadata(self, image_file: ImageFile, entry: LogEntry) -> None:
        """Stage 6: Write all metadata fields (nondestructive for tags)."""
        write_metadata(
            image_file.path,
            new_tags=getattr(image_file, "_new_tags", []),
            description=entry.description,
            file_hash=entry.file_hash,
            phash=entry.phash,
            is_duplicate=entry.is_duplicate or None,
            ai_real=entry.ai_real_label,
            dry_run=self.dry_run,
        )

    def _stage_rename(self, image_file: ImageFile, entry: LogEntry) -> None:
        """
        Stage 7: Rename the file.

        Only executes after a successful metadata write (guaranteed by
        stage ordering — if stage 6 raises, we never reach here).
        """
        new_path = self.renamer.rename(image_file, dry_run=self.dry_run)

        if new_path is None:
            self.logger.warning(f"Rename collision skipped: {image_file.path.name}")
            entry.new_path = image_file.path
        else:
            entry.new_path = new_path
