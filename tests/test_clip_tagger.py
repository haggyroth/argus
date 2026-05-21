"""
Tests for clip_tagger.py

Split into two groups:

1. Pure-function tests (no model, instant):
   - get_tags: threshold filtering, min/max caps, score ordering

2. Integration tests (load CLIP model, ~10s, GPU):
   - Marked @pytest.mark.slow — skipped by default, opt-in with -m slow
   - Verify real score ranges and AI/real classification on known images
"""

from __future__ import annotations

import pytest

from clip_tagger import CLIPTagger, ScoreResult, get_tags
from config import CLIP_MAX_TAGS, CLIP_MIN_TAGS, CLIP_TAG_THRESHOLD


# ---------------------------------------------------------------------------
# get_tags — pure function, no model
# ---------------------------------------------------------------------------

def _scores(**kwargs: float) -> dict[str, float]:
    return dict(kwargs)


def test_get_tags_above_threshold_returned():
    # Provide CLIP_MIN_TAGS items above threshold so the fallback floor
    # doesn't pull in the below-threshold item.
    scores = _scores(
        beach=0.40, ocean=0.35, sunset=0.30, nature=0.28, coast=0.25,
        car=0.10,  # this one should stay out
    )
    tags = get_tags(scores)
    assert "beach" in tags
    assert "ocean" in tags
    assert "car" not in tags


def test_get_tags_threshold_boundary_included():
    """Score exactly at threshold must be included; just below must not."""
    # Need CLIP_MIN_TAGS items at-or-above threshold so the fallback doesn't fire.
    above = {f"above_{i}": CLIP_TAG_THRESHOLD + 0.01 * (i + 1) for i in range(CLIP_MIN_TAGS)}
    scores = {**above, "forest": CLIP_TAG_THRESHOLD, "sky": CLIP_TAG_THRESHOLD - 0.01}
    tags = get_tags(scores)
    assert "forest" in tags
    assert "sky" not in tags


def test_get_tags_max_cap():
    """get_tags must never return more than CLIP_MAX_TAGS items."""
    scores = {f"tag_{i}": 0.30 + i * 0.001 for i in range(20)}
    tags = get_tags(scores)
    assert len(tags) <= CLIP_MAX_TAGS


def test_get_tags_min_floor_when_few_above_threshold():
    """
    When fewer than CLIP_MIN_TAGS pass the threshold, get_tags must still
    return at least CLIP_MIN_TAGS by relaxing to top-N.
    """
    scores = _scores(
        alpha=CLIP_TAG_THRESHOLD + 0.01,  # 1 above threshold
        beta=0.10,
        gamma=0.09,
        delta=0.08,
        epsilon=0.07,
        zeta=0.06,
    )
    tags = get_tags(scores)
    assert len(tags) >= CLIP_MIN_TAGS


def test_get_tags_sorted_descending_by_score():
    """Tags should be ordered by score, highest first."""
    scores = _scores(low=0.25, high=0.45, mid=0.35)
    tags = get_tags(scores)
    # Reconstruct scores for the returned tags and check descending order
    returned_scores = [scores[t] for t in tags]
    assert returned_scores == sorted(returned_scores, reverse=True)


def test_get_tags_empty_scores_returns_empty():
    """Edge case: empty vocabulary → empty result (no crash)."""
    assert get_tags({}) == []


def test_get_tags_all_below_threshold_returns_min():
    """When everything is below threshold, return top CLIP_MIN_TAGS."""
    scores = {f"t{i}": 0.01 * (i + 1) for i in range(10)}
    tags = get_tags(scores)
    assert len(tags) == CLIP_MIN_TAGS


def test_get_tags_exactly_min_above_threshold():
    """Exactly CLIP_MIN_TAGS above threshold → return all of them."""
    scores = {f"t{i}": CLIP_TAG_THRESHOLD + 0.01 for i in range(CLIP_MIN_TAGS)}
    scores["below"] = 0.10
    tags = get_tags(scores)
    above = [k for k, v in scores.items() if v >= CLIP_TAG_THRESHOLD]
    for t in above:
        assert t in tags


# ---------------------------------------------------------------------------
# ScoreResult dataclass
# ---------------------------------------------------------------------------

def test_score_result_fields():
    r = ScoreResult(
        scores={"beach": 0.35},
        ai_real_label="photo",
        ai_real_confidence=0.88,
    )
    assert r.scores["beach"] == 0.35
    assert r.ai_real_label == "photo"
    assert r.ai_real_confidence == 0.88


# ---------------------------------------------------------------------------
# Integration tests — require CLIP model (~350MB, ~10s on GPU)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_clip_scores_beach_image(real_image):
    """
    The first test image (a misty forest scene) should score high on
    nature-related vocabulary terms when processed by the real CLIP model.
    """
    tagger = CLIPTagger()
    result = tagger.process(real_image)
    assert isinstance(result, ScoreResult)
    assert len(result.scores) > 0

    # Nature-related terms should score above threshold
    nature_terms = ["forest", "trees", "mountain", "nature", "outdoor"]
    above = [t for t in nature_terms if result.scores.get(t, 0) >= CLIP_TAG_THRESHOLD]
    assert len(above) >= 1, (
        f"Expected at least one nature term above {CLIP_TAG_THRESHOLD}, "
        f"got scores: { {t: result.scores.get(t) for t in nature_terms} }"
    )


@pytest.mark.slow
def test_clip_ai_real_label_is_valid(real_image):
    tagger = CLIPTagger()
    result = tagger.process(real_image)
    from config import TAG_AI_GENERATED, TAG_REAL_PHOTO
    assert result.ai_real_label in (TAG_AI_GENERATED, TAG_REAL_PHOTO)
    assert 0.0 <= result.ai_real_confidence <= 1.0


@pytest.mark.slow
def test_clip_warm_up_idempotent(real_image):
    """Calling warm_up twice must not crash or reload the model."""
    tagger = CLIPTagger()
    tagger.warm_up()
    model_id_before = id(tagger._model)
    tagger.warm_up()
    assert id(tagger._model) == model_id_before
