# Argus

A fully local AI agent that organizes, renames, and semantically tags your photo
library using CLIP + Qwen3.5-4B — with **no database, no cloud, no API keys**.
All state lives in EXIF/IPTC/XMP metadata inside the image files themselves.

---

## Features

- **Semantic tags** via CLIP ViT-B/32 pre-scoring + Qwen3.5-4B vision refinement (5–10 tags per image)
- **Free-form descriptions** written to `XMP:Description`
- **AI vs. real-photo classification** via Qwen vision reasoning
- **Exact duplicate detection** via SHA-256
- **Near-duplicate detection** via perceptual hash (DCT-based, Hamming distance)
- **Rename** images to `{folder_name}_{sequence:03d}.{ext}`
- **Nondestructive** — merges tags, never removes existing metadata
- **Dry-run mode** — preview every change before writing
- **Resume support** — skips already-processed images (`--force` to reprocess)
- **Interactive chat agent** — conversational interface to query, tag, rename, and explore your library in natural language

---

## How It Works

```
Image
  │
  ├─► CLIP ViT-B/32          raw cosine scores for ~250 vocabulary terms
  │                                       │
  │                                       ▼
  └─► Qwen3.5-4B (LM Studio) ◄─── scores as context
        ├─► refined_tags   → XMP:Subject / IPTC:Keywords
        ├─► description    → XMP:Description
        └─► ai_real        → Argus:AIReal
```

CLIP runs cheap and fast; its scores give Qwen a head start so it refines rather
than discovers from scratch. CLIP handles vocabulary breadth; Qwen handles
semantic depth, ambiguity, and natural-language description.

---

## Requirements

| Dependency | Notes |
|---|---|
| Python 3.10+ | 3.12 recommended; 3.14 lacks PyTorch CUDA wheels |
| [ExifTool](https://exiftool.org/) | System install required |
| [LM Studio](https://lmstudio.ai/) | Must be running with Qwen3.5-4B loaded |
| NVIDIA GPU (recommended) | CLIP + Qwen fit in ~6 GB VRAM |

---

## Setup

### 1. Install ExifTool

```bash
# macOS
brew install exiftool

# Ubuntu / Debian
sudo apt install libimage-exiftool-perl

# Windows
winget install --id OliverBetz.ExifTool
# If not on PATH, set EXIFTOOL_BINARY in .env to the full path
```

### 2. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

### 3. Start LM Studio

1. Open LM Studio and load **Qwen3.5-4B** (or any Qwen3 vision model)
2. Go to **Local Server** tab → **Start Server**
3. Note the model identifier shown in the API tab

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env — set LMS_MODEL to match exactly what LM Studio shows in its API tab
```

### 5. Register the Argus XMP namespace

```bash
python main.py --setup-config
```

This writes `~/.exiftool/Argus.cfg`, which teaches ExifTool about the custom
`Argus:` metadata fields. Only needs to be run once per machine.

---

## Usage

### Batch mode

```bash
# Preview all changes — nothing is written
python main.py ~/Photos --dry-run

# Full run
python main.py ~/Photos

# Multiple root directories
python main.py ~/Photos ~/Downloads/camera-roll

# Force reprocess already-tagged images
python main.py ~/Photos --force

# Save run log
python main.py ~/Photos --log-file run.log
```

### Chat agent

```bash
# Interactive session on a specific folder
python main.py --chat ~/Photos

# Start without a folder (you can specify one mid-session)
python main.py --chat
```

The chat agent understands natural language. Example session:

```
> summarize the library
The library contains 312 images (4.2 GB). 287 have been processed, 25 are
untagged. 14 are AI-generated. 3 duplicate groups were found.

> find all the AI-generated ones
[calls search_images → returns 14 results]
Here are the 14 AI-generated images: ...

> tag these three as "for-review"
[calls write_tags on each, confirms additive write]

> rename beach_photo_001.jpg to vacation_2024_001.jpg
This will rename beach_photo_001.jpg → vacation_2024_001.jpg.
Proceed? [yes/no] > yes
```

**Confirmation policy:**
- Read-only tools (scan, search, summarize, show duplicates): execute immediately
- `process_images` affecting more than 10 files: shows dry-run summary first, requires confirmation
- `rename_image`: always requires confirmation

---

## Metadata Written

| Field | Contents |
|---|---|
| `XMP:Subject` | All tags (union-merged, never removed) |
| `IPTC:Keywords` | Same tags (for broad app compatibility) |
| `XMP:Description` | Qwen-generated factual description |
| `Argus:FileHash` | SHA-256 hex digest |
| `Argus:PHash` | Perceptual hash (16 hex chars) |
| `Argus:IsDuplicate` | `true` if a duplicate was detected |
| `Argus:AIReal` | `"ai-generated"` or `"photo"` |

---

## Configuration

All tuneable constants live in `config.py` and can be overridden in `.env`:

| Variable | Default | Description |
|---|---|---|
| `CLIP_TAG_THRESHOLD` | `0.22` | Minimum cosine similarity for a CLIP tag |
| `CLIP_MAX_TAGS` | `8` | Max tags from CLIP per image |
| `CLIP_MIN_TAGS` | `5` | Minimum tags (fallback to top-N if below threshold) |
| `PHASH_HAMMING_THRESHOLD` | `10` | Near-duplicate sensitivity |
| `SEQUENCE_PAD_WIDTH` | `3` | Zero-padding for sequence numbers (`007`) |
| `LMS_BASE_URL` | `http://localhost:1234/v1` | LM Studio server URL |
| `LMS_MODEL` | `qwen3.5-4b` | Must match exactly what LM Studio shows |
| `CONFIRM_THRESHOLD` | `10` | Files above this count require confirmation |

To extend or replace the tag vocabulary, edit `CLIP_VOCABULARY` in `config.py`.

---

## Agent Memory

After each chat session, Argus writes a summary to `~/.argus/memory.yaml`:

```yaml
tag_corrections:
  abstract: geometric-pattern    # corrections you taught it
rejected_tags:
  - blurry                       # tags to never suggest
style_notes: Prefer specific over generic tags.
session_summaries:
  - "Tagged 45 vacation photos, user prefers location tags."
```

This memory is injected into the system prompt at the start of each session so
the agent improves over time without retraining.

---

## Module Structure

```
argus/
├── main.py          CLI entry point (batch + chat modes)
├── pipeline.py      Seven-stage orchestrator (hash → CLIP → Qwen → write → rename)
├── scanner.py       Recursive file walker with per-folder sequence counters
├── hasher.py        SHA-256 + DCT perceptual hash + duplicate registry
├── clip_tagger.py   CLIP ViT-B/32 scoring (returns raw cosine scores)
├── vision_llm.py    Qwen3.5-4B client via LM Studio (process + chat modes)
├── metadata.py      ExifTool read/write wrapper (additive, nondestructive)
├── renamer.py       Filename generation + collision-safe rename
├── config.py        All thresholds, vocabulary, constants
├── logger.py        Structured LogEntry + run summary
├── tools.py         Chat agent tool implementations + OpenAI schemas
├── agent_memory.py  Persistent YAML memory (~/.argus/memory.yaml)
├── chat.py          Conversational loop with confirmation gate
├── tests/           pytest suite (104 tests)
├── .env.example     Environment template
└── requirements.txt
```

---

## Design Invariants

1. **No image-state database.** All image state lives in metadata. No SQLite, no sidecars, no JSON caches.
2. **Nondestructive metadata.** Tags are always union-merged (`+=`). Existing user metadata is never removed.
3. **Rename after write.** Files are only renamed after a successful metadata write.
4. **Per-image error isolation.** A failure on one image never aborts the run.
5. **Idempotent runs.** Running twice is safe — already-processed images are skipped.

---

## Running Tests

```bash
# Fast tests (no ML model required)
pytest tests/ -m "not slow" --ignore=tests/test_clip_tagger.py

# All tests including CLIP model tests (requires GPU)
pytest tests/ -m "not slow"

# Full suite including slow CLIP inference tests
pytest tests/
```
