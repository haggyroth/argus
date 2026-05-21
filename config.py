"""
config.py
---------
All tunable constants, thresholds, and settings for Argus.
Edit this file to adjust agent behavior without touching logic.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# CLIP Model
# ---------------------------------------------------------------------------

CLIP_MODEL_NAME: str = "ViT-B/32"
# Minimum cosine similarity score for a CLIP tag to be accepted
CLIP_TAG_THRESHOLD: float = float(os.getenv("CLIP_TAG_THRESHOLD", "0.22"))
# Number of top tags to keep per image (within threshold)
CLIP_MAX_TAGS: int = 8
CLIP_MIN_TAGS: int = 5

# Text prompts used to classify AI-generated vs real photos
CLIP_AI_PROMPT: str = "an AI-generated image"
CLIP_REAL_PROMPT: str = "a real photograph"

# ---------------------------------------------------------------------------
# Hashing & Duplicate Detection
# ---------------------------------------------------------------------------

# Maximum Hamming distance (out of 64 bits) for near-duplicate detection
PHASH_HAMMING_THRESHOLD: int = int(os.getenv("PHASH_HAMMING_THRESHOLD", "10"))

# ---------------------------------------------------------------------------
# Metadata Namespace
# ---------------------------------------------------------------------------

# Custom XMP namespace prefix written by this agent
AGENT_NS: str = "Argus"

# XMP field names — custom namespaces require the "XMP-" prefix in ExifTool
FIELD_FILE_HASH: str = f"XMP-{AGENT_NS}:FileHash"
FIELD_PHASH: str = f"XMP-{AGENT_NS}:PHash"
FIELD_IS_DUPLICATE: str = f"XMP-{AGENT_NS}:IsDuplicate"
FIELD_AI_REAL: str = f"XMP-{AGENT_NS}:AIReal"

# Standard tag fields (IPTC + XMP)
# Keys use ExifTool family-1 group names (read_metadata uses -G1).
# XMP Dublin Core fields appear as XMP-dc:* under -G1.
FIELD_SUBJECT: str = "XMP-dc:Subject"
FIELD_IPTC_KEYWORDS: str = "IPTC:Keywords"
FIELD_DESCRIPTION: str = "XMP-dc:Description"

# ---------------------------------------------------------------------------
# Tag Values
# ---------------------------------------------------------------------------

TAG_AI_GENERATED: str = "ai-generated"
TAG_REAL_PHOTO: str = "photo"
TAG_DUPLICATE: str = "duplicate"

# ---------------------------------------------------------------------------
# Renaming
# ---------------------------------------------------------------------------

# Zero-padded width for sequence numbers  e.g. 007
SEQUENCE_PAD_WIDTH: int = 3

# ---------------------------------------------------------------------------
# File Extensions
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".tiff", ".tif",
    ".webp", ".heic", ".heif", ".bmp",
})

# ---------------------------------------------------------------------------
# Chat Agent
# ---------------------------------------------------------------------------

# Batch ops affecting more than this many files require explicit confirmation
CONFIRM_THRESHOLD: int = int(os.getenv("CONFIRM_THRESHOLD", "10"))

# Path to agent memory file (learned preferences, session summaries)
AGENT_MEMORY_PATH: str = os.getenv(
    "AGENT_MEMORY_PATH",
    str(Path.home() / ".argus" / "memory.yaml"),
)

# ---------------------------------------------------------------------------
# LM Studio (Qwen3.5-4B)
# ---------------------------------------------------------------------------
# LMS_MODEL must match the model identifier shown in LM Studio's API tab exactly.
# Check: LM Studio → Local Server → API tab, or GET /v1/models while server is running.

LMS_BASE_URL: str = os.getenv("LMS_BASE_URL", "http://localhost:1234/v1")
LMS_MODEL: str = os.getenv("LMS_MODEL", "qwen3.5-4b")

# ---------------------------------------------------------------------------
# ExifTool
# ---------------------------------------------------------------------------

# Path to exiftool binary — assumes it's on PATH; override if needed
EXIFTOOL_BINARY: str = os.getenv("EXIFTOOL_BINARY", "exiftool")

# ---------------------------------------------------------------------------
# CLIP Vocabulary
# ---------------------------------------------------------------------------
# Curated ~250-term vocabulary covering scene types, subjects, lighting,
# mood, composition, and image quality. Extend freely.

CLIP_VOCABULARY: list[str] = [
    # --- Scenes & Environments ---
    "beach", "ocean", "lake", "river", "waterfall", "forest", "jungle",
    "desert", "mountains", "snow", "glacier", "valley", "canyon", "cave",
    "field", "meadow", "farm", "vineyard", "garden", "park", "urban-street",
    "city-skyline", "rooftop", "alley", "highway", "bridge", "tunnel",
    "airport", "train-station", "harbor", "marina", "pier", "lighthouse",
    "ruins", "castle", "church", "mosque", "temple", "cemetery",
    "indoor-room", "bedroom", "kitchen", "bathroom", "office", "library",
    "restaurant", "cafe", "bar", "gym", "warehouse", "studio",

    # --- Subjects ---
    "person", "portrait", "crowd", "child", "elderly-person",
    "dog", "cat", "horse", "bird", "fish", "insect", "wildlife",
    "flower", "tree", "leaf", "fruit", "vegetable",
    "car", "motorcycle", "bicycle", "bus", "train", "airplane", "boat",
    "building", "skyscraper", "house", "architecture",
    "food", "drink", "coffee", "wine", "street-food",
    "book", "phone", "laptop", "camera", "instrument",

    # --- Lighting & Time of Day ---
    "golden-hour", "blue-hour", "sunrise", "sunset", "midday-sun",
    "overcast", "dramatic-lighting", "backlit", "silhouette",
    "night-scene", "neon-lights", "candlelight", "studio-lighting",
    "fog", "mist", "rain", "storm-clouds", "rainbow", "lightning",

    # --- Mood & Aesthetic ---
    "peaceful", "dramatic", "melancholy", "joyful", "mysterious",
    "romantic", "eerie", "nostalgic", "minimalist", "chaotic",
    "cozy", "vibrant", "gritty", "ethereal", "surreal",

    # --- Composition ---
    "aerial-view", "birds-eye-view", "close-up", "macro",
    "wide-angle", "panorama", "symmetry", "leading-lines",
    "reflection", "shadow", "texture", "pattern", "abstract",
    "bokeh", "shallow-depth-of-field", "long-exposure",

    # --- Color Palette ---
    "black-and-white", "monochrome", "warm-tones", "cool-tones",
    "pastel-colors", "high-contrast", "muted-palette", "vivid-colors",

    # --- Technical / Quality ---
    "sharp-focus", "motion-blur", "noise-grain", "overexposed",
    "underexposed", "HDR", "raw-photo", "film-photo", "polaroid",

    # --- AI Aesthetic Indicators ---
    "digital-art", "3d-render", "illustration", "painting",
    "concept-art", "fantasy-art", "photorealistic-render",
    "generative-art", "synthetic-image",
]
