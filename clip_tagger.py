"""
clip_tagger.py
--------------
CLIP-based image scorer and AI-vs-real classifier.

Uses OpenAI's CLIP (ViT-B/32) to produce a raw cosine similarity score for
every term in the vocabulary. The calling pipeline (or Qwen) decides which
scores become final tags; see get_tags() for the CLIP-only fallback path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import (
    CLIP_MODEL_NAME,
    CLIP_TAG_THRESHOLD,
    CLIP_MAX_TAGS,
    CLIP_MIN_TAGS,
    CLIP_AI_PROMPT,
    CLIP_REAL_PROMPT,
    CLIP_VOCABULARY,
    TAG_AI_GENERATED,
    TAG_REAL_PHOTO,
)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ScoreResult:
    scores: dict[str, float]      # vocab term → cosine similarity
    ai_real_label: str            # TAG_AI_GENERATED or TAG_REAL_PHOTO (CLIP-based)
    ai_real_confidence: float     # cosine score of the winning prompt


# ---------------------------------------------------------------------------
# Tagger
# ---------------------------------------------------------------------------

class CLIPTagger:
    """
    Wraps a CLIP model for batch-efficient image scoring and classification.

    The model and text embeddings are loaded lazily on first use to avoid
    startup cost during dry-run or metadata-only modes.

    Usage::

        tagger = CLIPTagger()
        result = tagger.process(Path("photo.jpg"))
        tags = get_tags(result.scores)   # CLIP-only fallback tag selection
    """

    def __init__(self):
        self._model = None
        self._preprocess = None
        self._device: Optional[str] = None

        # Precomputed text embeddings (loaded once, reused per image)
        self._vocab_embeddings = None    # shape: (len(CLIP_VOCABULARY), embed_dim)
        self._ai_real_embeddings = None  # shape: (2, embed_dim)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, path: Path) -> ScoreResult:
        """
        Run CLIP inference on a single image.

        Returns raw vocabulary scores and a CLIP-based AI/real classification.
        Qwen refines these scores into final tags in Stage 4b of the pipeline;
        get_tags() is the fallback when Qwen is unavailable.
        """
        self._ensure_loaded()
        image_emb = self._encode_image(path)
        scores = self._score_vocabulary(image_emb)
        label, confidence = self._classify_ai_real(image_emb)
        return ScoreResult(scores=scores, ai_real_label=label, ai_real_confidence=confidence)

    def warm_up(self) -> None:
        """
        Explicitly trigger model + embedding load.

        Call before the main loop to pay the load cost once upfront
        rather than on the first image.
        """
        self._ensure_loaded()

    # ------------------------------------------------------------------
    # Internal: model management
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._model, self._preprocess, self._device = _load_clip_model()
        self._vocab_embeddings = _encode_text_batch(
            CLIP_VOCABULARY, self._model, self._device
        )
        self._ai_real_embeddings = _encode_text_batch(
            [CLIP_AI_PROMPT, CLIP_REAL_PROMPT], self._model, self._device
        )

    # ------------------------------------------------------------------
    # Internal: inference
    # ------------------------------------------------------------------

    def _encode_image(self, path: Path):
        """Load, preprocess, and L2-normalize an image into a CLIP embedding."""
        import torch
        import torch.nn.functional as F
        from PIL import Image

        img = Image.open(path).convert("RGB")
        tensor = self._preprocess(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            emb = self._model.encode_image(tensor)
        return F.normalize(emb, dim=-1)

    def _classify_ai_real(self, image_emb) -> tuple[str, float]:
        """
        Compare image embedding against AI-generated and real-photo prompts.

        Returns (label, confidence) where label is TAG_AI_GENERATED or
        TAG_REAL_PHOTO and confidence is the winning prompt's cosine score.
        """
        sims = _cosine_similarity_batch(image_emb, self._ai_real_embeddings)
        ai_score, real_score = float(sims[0]), float(sims[1])
        if ai_score > real_score:
            return TAG_AI_GENERATED, ai_score
        return TAG_REAL_PHOTO, real_score

    def _score_vocabulary(self, image_emb) -> dict[str, float]:
        """Return {term: cosine_similarity} for every term in CLIP_VOCABULARY."""
        sims = _cosine_similarity_batch(image_emb, self._vocab_embeddings)
        return {term: float(score) for term, score in zip(CLIP_VOCABULARY, sims)}


# ---------------------------------------------------------------------------
# Module-level helpers — pure functions, easy to test in isolation
# ---------------------------------------------------------------------------

def _load_clip_model():
    """
    Load CLIP ViT-B/32.  Uses CUDA if available, falls back to CPU.
    Returns (model, preprocess, device).
    """
    try:
        import clip
    except ImportError:
        raise ImportError(
            "CLIP not installed. Run: "
            "pip install git+https://github.com/openai/CLIP.git"
        )
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(CLIP_MODEL_NAME, device=device)
    model.eval()
    return model, preprocess, device


def _encode_text_batch(texts: list[str], model, device: str):
    """
    Tokenize and encode text strings with CLIP.
    Returns an L2-normalized tensor of shape (len(texts), embed_dim).
    """
    import clip
    import torch
    import torch.nn.functional as F

    tokens = clip.tokenize(texts).to(device)
    with torch.no_grad():
        embs = model.encode_text(tokens)
    return F.normalize(embs, dim=-1)


def _cosine_similarity_batch(image_emb, text_embs):
    """
    Dot product of L2-normalized embeddings = cosine similarity.
    Returns a 1-D numpy float32 array of length N (one score per text).
    """
    sims = (image_emb @ text_embs.T).squeeze(0)
    return sims.cpu().float().numpy()


def get_tags(scores: dict[str, float]) -> list[str]:
    """
    Select final tags from raw CLIP scores.

    CLIP-only fallback used when Qwen is unavailable. Filters by
    CLIP_TAG_THRESHOLD, caps at CLIP_MAX_TAGS, guarantees at least
    CLIP_MIN_TAGS by relaxing the threshold if needed.
    """
    above = sorted(
        [(t, s) for t, s in scores.items() if s >= CLIP_TAG_THRESHOLD],
        key=lambda x: x[1],
        reverse=True,
    )
    if len(above) >= CLIP_MIN_TAGS:
        return [t for t, _ in above[:CLIP_MAX_TAGS]]

    # Fewer than CLIP_MIN_TAGS passed threshold — take top-N regardless
    all_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [t for t, _ in all_sorted[:CLIP_MIN_TAGS]]
