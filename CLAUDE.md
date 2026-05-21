# CLAUDE.md — Argus

This file is the authoritative context document for this project.
Read it in full before writing or modifying any code.

---

## What This Project Is

A fully local AI agent that organizes, renames, and semantically tags a photo
library. It runs entirely on-device — no cloud APIs, no external databases, no
sidecar files. All state (tags, hashes, classifications, descriptions) lives
inside the image files themselves as EXIF/IPTC/XMP metadata.

The agent is designed to be run on demand against one or more root directories.
It is nondestructive by design: it only adds metadata, never removes it, and
only renames files after a successful metadata write.

---

## Hardware Context

This matters for every performance and architecture decision.

- **GPU**: RTX 4070 Super 12GB GDDR6X — Ada Lovelace arch, full BF16 support.
  ~8–9GB budget after CLIP + Qwen are both loaded; headroom for larger models.
- **CPU**: Ryzen 9 3900x (12c/24t) — fast enough for CPU-side tasks (ExifTool,
  hashing, CLIP preprocessing) without becoming a bottleneck.
- **RAM**: 64GB — ample. KV cache, model overflow, and large photo buffers all
  fit comfortably.
- **Target throughput**: ~5–15 seconds per image is acceptable. This agent is
  designed to run as an overnight batch job, not a real-time tool.

---

## Core Design Invariants

These are not negotiable. Do not introduce changes that violate them.

1. **No image-state database.** All persistence for image state lives in image
   metadata. There are no SQLite files, JSON caches, or sidecars for image data.
   The only in-memory image state is the per-run duplicate registry, rebuilt
   from `Argus:FileHash` each run. Agent preferences and learned behavior
   are the one exception — these live in `~/.argus/memory.yaml` (a small
   human-readable file, not a relational database).

2. **Nondestructive metadata.** Tags are unioned, never replaced. Existing
   user metadata is never touched. The `+=` ExifTool operator is used for
   all tag writes. `Argus:*` fields may be overwritten (they are
   agent-owned), but `XMP:Subject` and `IPTC:Keywords` are always additive.

3. **Rename after write.** File renaming only occurs after metadata has been
   successfully written. If the metadata write raises, the rename is skipped.
   This prevents orphaned renames where a file has a new name but no tags.

4. **Per-image error isolation.** A failure on one image must never abort the
   run. Every image is processed inside a try/except in `pipeline.py`. The
   error is recorded in the `LogEntry` and the run continues.

5. **Idempotent runs.** Running the agent twice on the same library must be
   safe. Hashes already present in `Argus:FileHash` are read from
   metadata and not recomputed. Files already named correctly are not renamed.
   Tags already present are not duplicated (set union).

---

## Architecture Overview

### Two-Stage Intelligence Pipeline (Batch Mode)

```
Image
  │
  ├─► [Stage A] CLIP ViT-B/32 (in-process, ~350MB VRAM)
  │     └─► Raw cosine scores for ~250 vocabulary terms
  │                     │
  │                     ▼
  └─► [Stage B] Qwen3.5-4B via LM Studio (localhost:1234)
        ├─► Input: image (base64) + CLIP scores as context
        ├─► Thinking mode: reasons about ambiguous content
        └─► Output (JSON):
              ├─► refined_tags: list[str]      → XMP:Subject / IPTC:Keywords
              ├─► description: str             → XMP:Description
              └─► ai_real: "ai-generated"|"photo"  → Argus:AIReal
```

CLIP runs first and cheap. Its scores are injected into Qwen's prompt as
structured context so Qwen doesn't start from zero — it refines and reasons
rather than discovering from scratch. CLIP handles vocabulary breadth; Qwen
handles semantic depth, ambiguity, and free-form description.

### Chat Agent Mode (Phase 4)

A conversational loop where the user directs the agent in natural language.
Qwen acts as the reasoning core with access to tools that wrap the existing
pipeline, metadata, and file operations.

```
┌─────────────────────────────────────────────────────────────────┐
│  user terminal                                                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │ natural language
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  chat.py  — conversation loop                                   │
│  · renders messages, streams output                             │
│  · intercepts tool calls requiring confirmation                 │
│  · enforce: propose → confirm → execute for big ops            │
└──────────────────────────┬──────────────────────────────────────┘
                           │ messages + tool results
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  vision_llm.py (chat mode) — Qwen3.5-4B via LM Studio          │
│  · system prompt includes agent memory + library summary        │
│  · calls tools when it needs to act, not just respond           │
│  · thinking mode on for complex multi-step decisions            │
└──────────────────────────┬──────────────────────────────────────┘
                           │ tool calls
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  tools.py — tool implementations                                │
│  scan_library · search_images · process_images                  │
│  write_tags · write_description · rename_image                  │
│  show_duplicates · summarize_library                            │
└─────────────────────────────────────────────────────────────────┘
                           │ wraps existing modules
                           ▼
              scanner · pipeline · metadata · renamer
```

**Confirmation policy:**
- Single-file ops: execute immediately, report result
- Batch ops affecting > `CONFIRM_THRESHOLD` files (default 10): always
  show a dry-run summary and wait for explicit `yes` before executing
- Destructive ops (rename, overwrite): always confirm regardless of count

**Agent memory** (`~/.argus/memory.yaml`):
- `tag_corrections`: tags the user has corrected ("abstract" → "geometric-pattern")
- `rejected_tags`: terms to never suggest for this library
- `style_notes`: free-form preferences Qwen writes to itself after sessions
- `session_summaries`: last N session digests for continuity across restarts

At session start, Qwen reads memory and injects it into its system prompt.
At session end, Qwen writes a brief summary and any corrections it learned.
This is how the agent adapts over time without a database.

### Process Model

Three separate processes, all local:

```
┌─────────────────────────┐    HTTP     ┌─────────────────────────┐
│  LM Studio (GUI app)    │◄───────────│  argus (your run)       │
│  Qwen3.5-4B Q4_K_M      │            │                         │
│  localhost:1234/v1      │            │  CLIP (in-process)      │
└─────────────────────────┘            │  vision_llm.py client   │
                                       │  metadata.py            │
┌─────────────────────────┐ subprocess │  pipeline.py / tools.py │
│  ExifTool (system)      │◄───────────│  chat.py (chat mode)    │
└─────────────────────────┘            └─────────────────────────┘
```

LM Studio must be running with the local server enabled and the model loaded
before invoking the agent. There is no CLI start command — it is managed
entirely through the LM Studio GUI. Enable the server under:
LM Studio → Local Server tab → Start Server.

---

## Module Reference

### Completed Modules (Phase 1) ✅

#### `config.py`
All constants. No logic. Edit this to tune behavior.
- `CLIP_MODEL_NAME = "ViT-B/32"`
- `CLIP_TAG_THRESHOLD = 0.22` — minimum cosine similarity for a CLIP tag
- `CLIP_MAX_TAGS = 8`, `CLIP_MIN_TAGS = 5`
- `CLIP_AI_PROMPT`, `CLIP_REAL_PROMPT` — used for old CLIP-only AI/real check (now superseded by Qwen but kept as fallback)
- `PHASH_HAMMING_THRESHOLD = 10` — Hamming distance for near-duplicate detection
- `SEQUENCE_PAD_WIDTH = 3` — e.g. `007`
- `AGENT_NS = "Argus"` — XMP namespace prefix
- `FIELD_FILE_HASH`, `FIELD_PHASH`, `FIELD_IS_DUPLICATE`, `FIELD_AI_REAL` — full field names
- `CLIP_VOCABULARY` — ~250 curated terms across scenes, subjects, lighting, mood, composition, color, quality, AI aesthetics

**Needs addition:** LM Studio endpoint config (`LMS_BASE_URL`, `LMS_MODEL`).
These should be read from `.env` via `python-dotenv`, not hardcoded.
`LMS_MODEL` must match the model identifier exactly as shown in LM Studio's
API tab (e.g. `"qwen3.5-4b"` — copy it from the LM Studio UI to avoid mismatches).

#### `logger.py`
- `LogEntry` dataclass: captures original_path, new_path, hashes, existing/added/final tags, ai_real_label + confidence, is_duplicate, duplicate_of, error, timestamp.
- `AgentLogger`: collects entries, prints per-image summaries and end-of-run stats.
- `LogEntry.summary()` produces formatted console output.
- `AgentLogger.print_summary()` prints aggregate counts (total, renamed, duplicates, AI-gen, errors).

**Needs addition:** `description` field on `LogEntry` for Qwen-generated `XMP:Description`.

#### `scanner.py`
- `ImageFile` dataclass: path, folder_name (normalized), sequence_number, existing_tags, existing_file_hash, existing_phash, already_classified.
- `FileScanner`: walks roots recursively, sorted for determinism, per-folder counters via `defaultdict`.
- `_normalize_folder_name()`: Unicode NFKD → ASCII, lowercase, non-alphanumeric → underscores. `"Sunset Lake 2024"` → `"sunset_lake_2024"`.

#### `metadata.py`
- `read_metadata(path)` → raw ExifTool JSON dict.
- `read_existing_tags(path)` → deduplicated union of `XMP:Subject` + `IPTC:Keywords`.
- `read_agent_fields(path)` → `{file_hash, phash, is_duplicate, ai_real}`.
- `write_metadata(path, *, new_tags, file_hash, phash, is_duplicate, ai_real, dry_run)` — uses ExifTool `+=` for tags, `=` for agent fields, `-overwrite_original` always.
- `merge_tags(existing, additions)` → sorted union, no removals.
- `write_exiftool_config(dest)` — writes the Perl config that registers the `Argus` XMP namespace.

**Needs addition:** `description` parameter to write `XMP:Description`.

#### `renamer.py`
- `build_new_filename(image_file)` → `"{folder_name}_{seq:03d}{ext}"`.
- `FileRenamer`: tracks planned renames to detect collisions. `rename()` returns new path or `None` on collision. Uses `Path.rename()` (atomic on POSIX same-filesystem).

#### `pipeline.py`
Seven-stage orchestrator. All stages wrapped in try/except per image.
- Stage 1: Read metadata → populate `ImageFile`
- Stage 2/3: Hash + duplicate check
- Stage 4: CLIP scoring + AI/real (currently calls `CLIPTagger.process()` which returns final tags — **this stage must be refactored in Phase 2** to return raw scores instead)
- Stage 5: Tag merge
- Stage 6: Metadata write
- Stage 7: Rename

**Needs refactor in Phase 2:** Stage 4 splits into 4a (CLIP scores) and 4b (Qwen enrichment). Stage 5 consumes Qwen output instead of CLIP output directly.

#### `main.py`
CLI with argparse.
- `python -m agent.main /path/to/photos [--dry-run] [--log-file PATH] [--no-warmup] [--setup-config]`
- `--setup-config` writes the ExifTool Perl config to `~/.exiftool/Argus.cfg` and exits.
- Exit code 0 = clean run, 1 = any errors encountered.

---

### Stub Modules (Phase 2) 🔧

#### `hasher.py`
- `ImageHasher.process()` — fully structured, SHA-256 path complete.
- `_phash(path)` — **STUB**. Needs Pillow + numpy DCT implementation.
  ```
  Algorithm:
    1. Grayscale + resize to 32×32
    2. 2D DCT via numpy
    3. Take top-left 8×8 (low frequencies)
    4. Threshold at mean → 64-bit int
    5. Return as 16-char hex string
  ```
- `_hamming_distance(a, b)` — complete (`bin(a ^ b).count("1")`).

#### `clip_tagger.py`
- All inference methods are stubs: `_encode_image`, `_get_tags`, `_classify_ai_real`, `_score_vocabulary`, `_load_clip_model`, `_encode_text_batch`, `_cosine_similarity_batch`.
- **Phase 2 role change**: `CLIPTagger` should return a `ScoreResult` (raw `dict[str, float]` of vocab → cosine score) rather than a `TagResult` with final tags. Final tag selection moves to Qwen / the pipeline's tag-merge stage.
- Keep `_get_tags()` as a fallback path for when Qwen is unavailable.

#### `vision_llm.py` — **NEW, not yet created**
The Qwen3.5-4B client. Full spec below.

---

## Module To Build: `vision_llm.py`

### Responsibility
Send an image + CLIP scores to Qwen3.5-4B running in Ollama. Parse structured
JSON output. Return a typed result.

### Interface

```python
@dataclass
class LLMResult:
    refined_tags: list[str]       # final tags for XMP:Subject
    description: str              # free-form for XMP:Description
    ai_real: str                  # "ai-generated" | "photo"
    reasoning: str | None         # extracted <think> block if present
    raw_response: str             # full response for debugging

class VisionLLM:
    def __init__(self): ...
    def process(self, path: Path, clip_scores: dict[str, float]) -> LLMResult: ...
    def health_check(self) -> bool: ...  # GET localhost:11434/api/tags
```

### Prompt Design

System prompt (set once):
```
You are a photo metadata assistant. You will receive an image and a list of
CLIP pre-scores. Your job is to produce accurate, concise metadata.

Respond ONLY with a JSON object. No preamble, no markdown fences. Schema:
{
  "refined_tags": ["tag1", "tag2", ...],   // 5-10 descriptive tags, lowercase, hyphenated
  "description": "One or two sentence description of the image.",
  "ai_real": "photo" | "ai-generated"
}

Rules:
- Tags must be lowercase and use hyphens for multi-word terms (e.g. "golden-hour")
- Prefer specific over generic ("border-collie" over "dog" if clearly identifiable)
- The description must be a complete sentence, factual, not poetic
- For ai_real: lean toward "photo" unless you see clear AI generation artifacts
```

User message per image:
```
CLIP pre-scores (cosine similarity, threshold 0.22):
  Above threshold: beach: 0.41, sunset: 0.38, ocean: 0.35, golden-hour: 0.31
  Near threshold:  person: 0.24
  Selected below:  forest: 0.18, car: 0.11

[image attached as base64]
```

### Ollama API call
Use the `openai` Python client pointed at `OLLAMA_BASE_URL`:
```python
from openai import OpenAI
client = OpenAI(base_url=LMS_BASE_URL, api_key="lm-studio")  # api_key is ignored by LM Studio
response = client.chat.completions.create(
    model=LMS_MODEL,
    messages=[system_msg, user_msg_with_image],
    temperature=0.7,
    max_tokens=512,
)
```

Thinking mode: Qwen3.5 thinks by default. Strip `<think>...</think>` from the
response before JSON parsing. Store the thinking block in `LLMResult.reasoning`
for debugging. Do not pass it in conversation history on subsequent calls.

### Error handling
- If LM Studio is unreachable: raise `LLMUnavailableError` — pipeline catches
  this and falls back to CLIP-only tag selection. The most common cause is
  forgetting to start the LM Studio server or load the model before running.
- If JSON parse fails: retry once with a stricter prompt ("respond with ONLY
  valid JSON, no other text"). If second attempt fails, raise and fall back.
- Never let an LLM failure propagate past `pipeline.py`'s per-image try/except.

---

## `.env` File

Required at project root. Loaded by `config.py` via `python-dotenv`.

```ini
# LM Studio — must match exactly what LM Studio shows in its API tab
# Check: LM Studio → Local Server → API tab → model identifier
LMS_BASE_URL=http://localhost:1234/v1
LMS_MODEL=qwen3.5-4b

# Thresholds (override config.py defaults)
CLIP_TAG_THRESHOLD=0.22
PHASH_HAMMING_THRESHOLD=10

# ExifTool
EXIFTOOL_BINARY=exiftool
```

The `LMS_MODEL` value must be copied exactly from LM Studio's API tab — it is
not always the same as the filename. When in doubt, call `GET /v1/models` with
the server running and use the `id` field from the response.

---

## Project Layout (Final)

```
argus/
├── config.py          ✅ complete
├── logger.py          ✅ complete
├── scanner.py         ✅ complete
├── hasher.py          ✅ complete (SHA-256 + pHash)
├── clip_tagger.py     ✅ complete (returns ScoreResult)
├── vision_llm.py      ✅ complete (Qwen3.5-4B via LM Studio)
├── metadata.py        ✅ complete
├── renamer.py         ✅ complete
├── pipeline.py        ✅ complete (two-stage + resume support)
├── main.py            ✅ complete
├── tools.py           🔲 Phase 4 — tool implementations for chat agent
├── agent_memory.py    🔲 Phase 4 — read/write ~/.argus/memory.yaml
└── chat.py            🔲 Phase 4 — conversational loop
│
├── .venv/                 (Python 3.12 — system Python 3.14 lacks PyTorch CUDA wheels)
├── requirements.txt
├── .env                   (gitignored)
├── .env.example
└── CLAUDE.md              (this file)
```

---

## Build Strategy

### Phase 1 — Foundation ✅ Done
All modules scaffolded. `scanner`, `metadata`, `renamer`, `logger`, `pipeline`,
`main` are functionally complete. `hasher` and `clip_tagger` have stubs
documented with clear implementation specs.

---

### Phase 2 — Core Intelligence (Current Phase)

Build in this exact order. Each step is independently testable.

#### Step 2.1 — Environment & Config
- Add `python-dotenv` to `pyproject.toml`
- Update `config.py` to call `load_dotenv()` at import and read `LMS_BASE_URL`, `LMS_MODEL` from env
- Create `.env` and `.env.example`
- **Test**: `python -c "from agent.config import LMS_MODEL; print(LMS_MODEL)"`

#### Step 2.2 — pHash in `hasher.py`
- Implement `_phash(path)` using Pillow + numpy
- The DCT must produce a stable 16-char hex string across runs for identical images
- **Test**: same image → identical hash; JPEG re-save of same image → Hamming distance < 5; completely different image → Hamming distance > 20

#### Step 2.3 — CLIP inference in `clip_tagger.py`
- Implement `_load_clip_model()`, `_encode_text_batch()`, `_encode_image()`, `_cosine_similarity_batch()`
- Change return type of `process()` from `TagResult` to `ScoreResult` (`dict[str, float]`)
- Keep `_get_tags(scores)` as a standalone function that selects top-N above threshold (used as fallback)
- **Test**: known photo of a beach → `beach`, `ocean`, `water` all score > 0.22; known AI art → AI vocabulary terms score higher than photo terms

#### Step 2.4 — LM Studio health check
- Implement `VisionLLM.health_check()` — GET `http://localhost:1234/v1/models`
  and verify the response contains a model entry. LM Studio returns a standard
  OpenAI `/v1/models` response when the server is running.
- Add startup check to `pipeline.warm_up()`: if unreachable, log warning and
  set `self.llm_available = False` to trigger CLIP-only fallback mode.
- Note: LM Studio must already be running with the server enabled and the model
  loaded. The agent cannot start LM Studio programmatically.
- **Test**: with LM Studio server running + model loaded → returns True;
  with server stopped → returns False gracefully without raising

#### Step 2.5 — `vision_llm.py` full implementation
- Implement `VisionLLM.process(path, clip_scores)` per spec above
- Implement prompt construction (score formatting, image base64 encoding)
- Implement `<think>` block stripping
- Implement JSON parse with one retry
- Implement `LLMUnavailableError` fallback path
- **Test**: send a known test image → response parses cleanly to `LLMResult`; force JSON parse failure → retry fires; force LM Studio server off → fallback triggers without crash

#### Step 2.6 — Pipeline refactor
- Split Stage 4 into:
  - Stage 4a: `_stage_clip_score()` → `dict[str, float]`
  - Stage 4b: `_stage_llm_enrich()` → `LLMResult` (or fallback to CLIP-derived tags)
- Stage 5 tag merge consumes `LLMResult.refined_tags` (or CLIP fallback tags)
- Add `XMP:Description` write in Stage 6 from `LLMResult.description`
- Add `description` field to `LogEntry`
- **Test**: full dry-run on a test folder of 5 images → all stages fire, log output shows LLM-generated descriptions

#### Step 2.7 — Integration run
- Run `--dry-run` on a real photo folder
- Verify: no files modified, log output looks correct, descriptions make sense, tags are reasonable
- Run for real on a small folder (~20 images)
- Open images in a metadata viewer (e.g. exiftool CLI or digiKam) and verify fields

---

### Phase 3 — Hardening (After Phase 2 Works)

- **Tests**: pytest suite for each module. Priority order: `metadata.py` (most
  dangerous — touches files), `hasher.py` (correctness-critical), `renamer.py`
  (collision logic), `clip_tagger.py` (score stability).
- **Batch efficiency**: Currently processes images one at a time. CLIP can
  be batched (process N images per forward pass). Qwen via LM Studio is
  inherently sequential but could be pipelined with async.
- **Resume support**: Skip images where `Argus:FileHash` already present
  unless `--force` flag is passed. This makes reruns instant for already-processed files.
- **Vocabulary expansion**: The current ~250-term vocab is a starting point.
  Consider domain-specific extensions (e.g. if library is mostly wildlife: add
  species-level terms).

---

### Phase 4 — Chat Agent

Build in this order. Each step is independently testable.

#### Step 4.1 — Tool schema (`tools.py`)
Define all tools as OpenAI-compatible JSON schemas. Implement each as a Python
function that wraps existing modules. No LLM involvement yet — just the callable
layer.

Tools to implement:
- `scan_library(path)` → list of images with current metadata summary
- `search_images(tags, description, ai_real, is_duplicate)` → filtered image list
- `process_images(paths, dry_run)` → run full pipeline, return proposed changes
- `write_tags(path, add_tags)` → additive tag update on one image
- `write_description(path, description)` → update XMP:Description on one image
- `rename_image(path, new_name)` → rename one image with collision check
- `show_duplicates(path)` → list duplicate groups with canonical + dupe paths
- `summarize_library(path)` → aggregate stats (total, tagged, AI-gen, dupes)

**Test**: call each function directly in Python, verify correct output/behavior.

#### Step 4.2 — Agent memory (`agent_memory.py`)
Read and write `~/.argus/memory.yaml`. Functions:
- `load_memory() -> AgentMemory`
- `save_memory(memory: AgentMemory)`
- `format_for_prompt(memory: AgentMemory) -> str` — renders memory as a concise
  system prompt block Qwen can read

`AgentMemory` fields:
- `tag_corrections: dict[str, str]` — user-corrected tags
- `rejected_tags: list[str]` — never suggest these
- `style_notes: str` — free-form preferences (Qwen writes this)
- `session_summaries: list[str]` — last 5 session digests

**Test**: round-trip load/save; format_for_prompt produces readable output.

#### Step 4.3 — `vision_llm.py` chat mode
Add `VisionLLM.chat(messages, tools)` method alongside the existing `process()`
method. Uses LM Studio's tool-calling API (same OpenAI-compatible format).
Handles streaming output for responsive UX.
Returns either a text response or a `ToolCall` that `chat.py` dispatches.

#### Step 4.4 — Conversation loop (`chat.py`)
The main chat loop. Manages:
- Message history (trimmed to avoid context overflow)
- Tool call dispatch and result injection
- Confirmation gate: any tool call flagged `requires_confirmation=True` with
  count > `CONFIRM_THRESHOLD` is shown as a dry-run summary first
- Session end: calls `VisionLLM` to write a session summary + corrections to memory

Entry point: `python -m agent.main --chat [path]`

**Test**: run a full session — ask for a library summary, ask it to tag one
image, ask it to find duplicates, confirm a rename. Verify memory is updated
at session end.

#### Step 4.5 — Adaptive behavior
After a few real sessions, evaluate:
- Are `tag_corrections` and `rejected_tags` actually being applied?
- Is `style_notes` accumulating useful signal or noise?
- Are session summaries concise and accurate?

Tune the memory prompt format and Qwen's session-end instructions based on
what actually transfers useful context across restarts.

---

## Key Commands

```bash
# Activate venv (always use this Python for the project)
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux

# First-time ExifTool namespace setup
python -m agent.main --setup-config

# Before running the agent:
#   1. Open LM Studio
#   2. Load the Qwen3.5-4B model
#   3. Go to Local Server tab → Start Server
#   4. Confirm the model identifier shown in the API tab matches LMS_MODEL in .env

# Batch mode — dry run
python -m agent.main Photos/ --dry-run

# Batch mode — real run with log
python -m agent.main Photos/ --log-file run.log

# Batch mode — multiple roots
python -m agent.main Photos/ Downloads/camera-roll/

# Chat mode (Phase 4) — interactive agent on a folder
python -m agent.main --chat Photos/

# Chat mode — no folder (agent can ask or you can specify mid-session)
python -m agent.main --chat

# Verify LM Studio is reachable and check model identifier
curl http://localhost:1234/v1/models
```

---

## Decisions Already Made — Do Not Revisit

| Decision | Choice | Reason |
|---|---|---|
| VLM | Qwen3.5-4B via LM Studio | Fits in 12GB VRAM; vision + tool use + reasoning; already installed |
| CLIP model | ViT-B/32 | Speed/accuracy balance; ~350MB; runs on any GPU |
| CLIP role | Scorer only (context for Qwen) | Qwen makes final tag decisions |
| Serving | LM Studio (OpenAI-compatible API) | Already set up; model downloaded; GUI management; port 1234 |
| Metadata I/O | ExifTool via subprocess | Most reliable; handles all formats; custom XMP namespaces |
| Deployment | `.venv` on Python 3.12 (system is 3.14, no PyTorch CUDA wheels yet) | Agent needs direct filesystem access; single-machine tool |
| Image persistence | EXIF/XMP metadata only | No image-state database; files are self-describing |
| Agent persistence | `~/.argus/memory.yaml` | Learned preferences, tag corrections, session summaries — not image state |
| Chat interface | Terminal REPL, streaming output | No web UI needed; agent runs locally; rich CLI is sufficient |
| Confirmation policy | Propose → confirm for > 10 files or any rename | Prevents accidental bulk operations; single-file ops execute immediately |
| Duplicate registry | In-memory per run, seeded from metadata | Rebuilt from `Argus:FileHash` on each run |
| Rename scheme | `{folder_name}_{seq:03d}.{ext}` | Deterministic, human-readable, collision-safe |
| Python version | 3.10+ | Required for `frozenset[str]` type syntax used in config |
