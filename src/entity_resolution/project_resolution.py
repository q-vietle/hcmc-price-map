"""Project-NAME entity resolution: "The Prive" / "THE PRIVE" / "Prive Q2"
mapping to one project_id.

Deliberately a different axis from src/entity_resolution/resolve.py's
existing listing-duplicate resolution, which merges listings believed
to describe the same PHYSICAL property (by location/area/price/text
similarity). This module resolves project NAMES -- two listings for
different units in the same development should map to the same
project_id even though they are NOT duplicate listings of each other.
Both mechanisms can apply to the same listing at once.

Conservative by design, per the task's explicit instruction:

    exact normalized match -> alias -> careful fuzzy match -> needs_review

Never merges two DIFFERENT existing projects together automatically --
worst case for an ambiguous name is a new project_id created and
flagged needs_review, not an incorrect merge. A human (or a later,
deliberate pass) can merge two needs_review projects; this module never
does that unsupervised.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

from src.normalization import strip_accents

_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Above this score, two names are treated as certainly the same project
# ("The Prive" vs "THE PRIVE" normalize identically anyway; this
# threshold is for near-identical spelling variance like "Prive Q2").
FUZZY_AUTO_LINK_THRESHOLD = 0.92
# Below AUTO_LINK but above this, a near-miss is worth flagging for a
# human to look at -- but NOT auto-merged. Below this, the two names
# are treated as simply unrelated.
FUZZY_NEEDS_REVIEW_THRESHOLD = 0.80


def normalize_project_name(name: Optional[str]) -> Optional[str]:
    """Fold a project name to a comparable key: accent/case-insensitive,
    punctuation-insensitive. Returns None (not guessed) for empty input.
    """
    if not name:
        return None
    normalized = strip_accents(name).lower().strip()
    normalized = _PUNCT_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized or None


@dataclass(frozen=True)
class ProjectResolution:
    normalized_name: str
    matched_project_id: Optional[str]  # None means "create a new project"
    confidence: str  # "exact" | "fuzzy" | "needs_review"


def resolve_project_name(
    raw_name: str, existing_aliases: list[tuple[str, str]]
) -> Optional[ProjectResolution]:
    """existing_aliases: (alias_normalized, project_id) pairs already
    known, typically the full contents of the project_aliases table.

    Returns None if raw_name normalizes to nothing (empty/whitespace).
    """
    normalized = normalize_project_name(raw_name)
    if normalized is None:
        return None

    for alias_normalized, project_id in existing_aliases:
        if alias_normalized == normalized:
            return ProjectResolution(normalized, project_id, "exact")

    best_score = 0.0
    best_project_id: Optional[str] = None
    for alias_normalized, project_id in existing_aliases:
        score = SequenceMatcher(None, normalized, alias_normalized).ratio()
        if score > best_score:
            best_score = score
            best_project_id = project_id

    if best_score >= FUZZY_AUTO_LINK_THRESHOLD:
        return ProjectResolution(normalized, best_project_id, "fuzzy")
    if best_score >= FUZZY_NEEDS_REVIEW_THRESHOLD:
        return ProjectResolution(normalized, None, "needs_review")
    return ProjectResolution(normalized, None, "exact")
