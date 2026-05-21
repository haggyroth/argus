"""
main.py
-------
CLI entry point for Argus — the local photo intelligence agent.

Usage:
    python main.py /path/to/photos [options]

Options:
    --dry-run        Show planned changes without writing anything.
    --roots          One or more root directories to scan (space-separated).
    --log-file       Path to write the agent log (optional).
    --no-warmup      Skip CLIP model preload (loads lazily on first image).
    --setup-config   Write ExifTool Argus config file and exit.

Examples:
    python main.py ~/Photos --dry-run
    python main.py ~/Photos ~/Downloads/Pics --log-file run.log
    python main.py --setup-config
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from metadata import write_exiftool_config
from pipeline import Pipeline
from scanner import FileScanner
import chat as chat_module


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="argus",
        description="Argus - local photo intelligence agent: rename, tag, and deduplicate images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "roots",
        nargs="*",
        type=Path,
        metavar="ROOT",
        help="Root directories to scan. At least one required unless --setup-config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and log all changes without writing to disk.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional path for a persistent log file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess all images even if already tagged (overrides resume cache).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip CLIP model preload (model loads on first image instead).",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start the interactive chat agent instead of running a batch scan.",
    )
    parser.add_argument(
        "--setup-config",
        action="store_true",
        help=(
            "Write the ExifTool Argus namespace config to "
            "~/.exiftool/Argus.cfg and exit."
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run(
    roots: list[Path],
    dry_run: bool = False,
    force: bool = False,
    log_file: Path | None = None,
    warmup: bool = True,
) -> int:
    """
    Main agent run.

    Returns exit code (0 = success, 1 = errors encountered).
    """
    # Validate roots
    for root in roots:
        if not root.is_dir():
            print(f"ERROR: Not a directory: {root}", file=sys.stderr)
            return 1

    pipeline = Pipeline(dry_run=dry_run, force=force, log_file=log_file)

    if warmup:
        pipeline.warm_up()

    scanner = FileScanner(roots=roots)

    total = 0
    for image_file in scanner.scan():
        pipeline.process(image_file)
        total += 1

    if total == 0:
        pipeline.logger.info("No supported images found.")

    pipeline.logger.print_summary()

    errors = sum(1 for e in pipeline.logger.entries if e.error)
    return 0 if errors == 0 else 1


def setup_config() -> int:
    """Write ExifTool config and exit."""
    config_dir = Path.home() / ".exiftool"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "Argus.cfg"
    write_exiftool_config(config_path)
    print(f"ExifTool config written to: {config_path}")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args()

    # Setup mode
    if args.setup_config:
        sys.exit(setup_config())

    # Chat mode
    if args.chat:
        library = args.roots[0] if args.roots else None
        chat_module.run(library_path=library)
        sys.exit(0)

    # Require roots for normal operation
    if not args.roots:
        parser.error("At least one ROOT directory is required.")

    exit_code = run(
        roots=args.roots,
        dry_run=args.dry_run,
        force=args.force,
        log_file=args.log_file,
        warmup=not args.no_warmup,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
