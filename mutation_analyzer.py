"""
mutation_analyzer.py - Detects and classifies textual mutations between claim versions.
"""

import difflib
import re
from typing import Any

# Hedging / qualification words
HEDGING_WORDS = [
    "allegedly", "reportedly", "according to", "unconfirmed", "sources say",
    "may", "might", "could", "appears to", "seems", "possible",
    "claimed", "purported", "supposedly", "rumored", "unclear",
]

CERTAINTY_ESCALATORS = [
    "confirmed", "proven", "definitely", "absolutely", "fact",
    "truth", "reveals", "exposed", "undeniable", "irrefutable",
]

# Scope markers
EXPANSION_MAP = {
    "some": ["many", "most", "all", "every"],
    "few": ["some", "many", "most", "all"],
    "local": ["regional", "national", "global", "worldwide"],
    "occasionally": ["often", "frequently", "always"],
    "a few": ["several", "many", "numerous", "countless"],
}

REDUCTION_MAP = {v: k for k, vals in EXPANSION_MAP.items() for v in vals}

# Tense patterns
PAST_TENSE_PATTERNS = [
    r"\bwas\b", r"\bwere\b", r"\bhad\b", r"\bdid\b",
    r"\bsaid\b", r"\btold\b", r"\bclaimed\b",
]
PRESENT_TENSE_PATTERNS = [
    r"\bis\b", r"\bare\b", r"\bhas\b", r"\bdoes\b",
    r"\bsays\b", r"\btells\b", r"\bclaims\b",
]


def _extract_numbers(text: str) -> list[float]:
    """Extract all numbers from text."""
    return [float(n) for n in re.findall(r"[\d,]+(?:\.\d+)?", text.replace(",", ""))]


def _extract_sources_attributed(text: str) -> list[str]:
    """Extract source attributions like 'according to X' or 'X said'."""
    patterns = [
        r"according to ([^.]+)",
        r"([A-Z][a-z]+(?:\s[A-Z][a-z]+)*) (?:said|says|told|claims|claimed|reports|reported)",
        r"sources? (?:say|says|said|claim|claimed)",
        r"(?:per|via) ([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)",
    ]
    found = []
    for pat in patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        found.extend(matches)
    return found


def _count_hedging(text: str) -> int:
    """Count hedging words in text."""
    text_lower = text.lower()
    return sum(1 for hw in HEDGING_WORDS if hw in text_lower)


def _count_certainty(text: str) -> int:
    """Count certainty escalator words in text."""
    text_lower = text.lower()
    return sum(1 for ce in CERTAINTY_ESCALATORS if ce in text_lower)


def _detect_tense_shift(original: str, variant: str) -> bool:
    """Detect if variant shifted from past to present tense."""
    orig_past = sum(1 for p in PAST_TENSE_PATTERNS if re.search(p, original, re.IGNORECASE))
    orig_present = sum(1 for p in PRESENT_TENSE_PATTERNS if re.search(p, original, re.IGNORECASE))
    var_past = sum(1 for p in PAST_TENSE_PATTERNS if re.search(p, variant, re.IGNORECASE))
    var_present = sum(1 for p in PRESENT_TENSE_PATTERNS if re.search(p, variant, re.IGNORECASE))

    return (orig_past > orig_present) and (var_present > var_past)


def _detect_negation_flip(original: str, variant: str) -> bool:
    """Detect if negation was added or removed."""
    negation_words = ["not", "no", "never", "neither", "nor", "n't", "don't", "doesn't", "didn't", "won't", "cannot", "can't"]
    orig_neg = sum(1 for w in negation_words if w in original.lower())
    var_neg = sum(1 for w in negation_words if w in variant.lower())
    return orig_neg != var_neg


def _detect_scope_change(original: str, variant: str) -> str | None:
    """Detect scope expansion or reduction."""
    orig_lower = original.lower()
    var_lower = variant.lower()

    for base, expansions in EXPANSION_MAP.items():
        if base in orig_lower:
            for exp in expansions:
                if exp in var_lower and exp not in orig_lower:
                    return "scope_expansion"

    for expanded, base in REDUCTION_MAP.items():
        if expanded in orig_lower and base in var_lower and base not in orig_lower:
            return "scope_reduction"

    return None


def analyze_mutation(original: str, variant: str) -> dict[str, Any]:
    """
    Analyze textual mutations between an original claim and a variant.

    Args:
        original: The original (parent) claim text.
        variant: The variant (child) claim text.

    Returns:
        Dict with:
            - mutations: list[str] of detected mutation types
            - severity: str (low/medium/high/critical)
            - diff_ratio: float (0-1 similarity)
            - words_added: list[str]
            - words_removed: list[str]
            - key_changes: list[str] human-readable descriptions
    """
    mutations: list[str] = []
    key_changes: list[str] = []

    # Character-level diff
    matcher = difflib.SequenceMatcher(None, original.lower(), variant.lower())
    diff_ratio = matcher.ratio()

    # Word-level diff
    orig_words = set(re.findall(r"\b\w+\b", original.lower()))
    var_words = set(re.findall(r"\b\w+\b", variant.lower()))
    words_added = list(var_words - orig_words)
    words_removed = list(orig_words - var_words)

    # 1. Number inflation / deflation
    orig_nums = _extract_numbers(original)
    var_nums = _extract_numbers(variant)
    if orig_nums and var_nums:
        for on in orig_nums:
            for vn in var_nums:
                if vn > on * 1.2:
                    if "inflation" not in mutations:
                        mutations.append("inflation")
                        key_changes.append(f"Number inflated: {on:g} -> {vn:g}")
                elif vn < on * 0.8:
                    if "deflation" not in mutations:
                        mutations.append("deflation")
                        key_changes.append(f"Number deflated: {on:g} -> {vn:g}")

    # 2. Source fabrication / removal
    orig_sources = _extract_sources_attributed(original)
    var_sources = _extract_sources_attributed(variant)
    new_sources = [s for s in var_sources if s not in orig_sources]
    lost_sources = [s for s in orig_sources if s not in var_sources]
    if new_sources:
        mutations.append("source_fabrication")
        key_changes.append(f"New source attribution appeared: {', '.join(new_sources)}")
    if lost_sources:
        mutations.append("source_removal")
        key_changes.append(f"Source attribution dropped: {', '.join(lost_sources)}")

    # 3. Qualification drop / add
    orig_hedging = _count_hedging(original)
    var_hedging = _count_hedging(variant)
    if var_hedging < orig_hedging:
        mutations.append("qualification_drop")
        key_changes.append(f"Hedging language removed ({orig_hedging} -> {var_hedging} instances)")
    elif var_hedging > orig_hedging:
        mutations.append("qualification_add")
        key_changes.append(f"Hedging language added ({orig_hedging} -> {var_hedging} instances)")

    # 4. Actor change detection
    orig_actors = set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", original))
    var_actors = set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", variant))
    if orig_actors and var_actors:
        new_actors = var_actors - orig_actors
        lost_actors = orig_actors - var_actors
        if new_actors and lost_actors:
            mutations.append("actor_change")
            key_changes.append(f"Actor changed: {', '.join(lost_actors)} -> {', '.join(new_actors)}")

    # 5. Scope change
    scope = _detect_scope_change(original, variant)
    if scope:
        mutations.append(scope)
        key_changes.append(f"Scope change detected: {scope.replace('_', ' ')}")

    # 6. Tense shift
    if _detect_tense_shift(original, variant):
        mutations.append("tense_shift")
        key_changes.append("Tense shifted from past to present (makes old claim seem current)")

    # 7. Negation flip
    if _detect_negation_flip(original, variant):
        mutations.append("negation_flip")
        key_changes.append("Negation was added or removed, reversing the claim's meaning")

    # Compute severity
    severity_score = len(mutations)
    critical_types = {"negation_flip", "actor_change", "source_fabrication", "inflation"}
    if any(m in critical_types for m in mutations):
        severity_score += 2

    if severity_score >= 5:
        severity = "critical"
    elif severity_score >= 3:
        severity = "high"
    elif severity_score >= 1:
        severity = "medium"
    else:
        severity = "low"

    return {
        "mutations": mutations,
        "severity": severity,
        "diff_ratio": round(diff_ratio, 4),
        "words_added": words_added[:20],
        "words_removed": words_removed[:20],
        "key_changes": key_changes,
    }
