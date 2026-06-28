"""
qualification_tracker.py - Tracks hedging and certainty language across claim variants.
"""

import re
from typing import Any

HEDGING_WORDS = [
    "allegedly", "reportedly", "according to", "unconfirmed", "sources say",
    "may", "might", "could", "appears to", "seems", "possible",
    "claimed", "purported", "supposedly", "rumored", "unclear",
    "not clear", "unverified", "doubtful", "questionable",
]

CERTAINTY_ESCALATORS = [
    "confirmed", "proven", "definitely", "absolutely", "fact",
    "truth", "reveals", "exposed", "undeniable", "irrefutable",
    "certainly", "without doubt", "beyond question", "established",
]


def _count_matches(text: str, word_list: list[str]) -> int:
    """Count occurrences of words/phrases from a list in text."""
    text_lower = text.lower()
    return sum(1 for w in word_list if w in text_lower)


def _compute_hedging_ratio(text: str) -> float:
    """Compute ratio of hedging words to total word count."""
    word_count = len(re.findall(r"\b\w+\b", text))
    if word_count == 0:
        return 0.0
    hedge_count = _count_matches(text, HEDGING_WORDS)
    return round(hedge_count / word_count, 6)


def _compute_certainty_score(text: str) -> float:
    """Compute certainty escalator density."""
    word_count = len(re.findall(r"\b\w+\b", text))
    if word_count == 0:
        return 0.0
    cert_count = _count_matches(text, CERTAINTY_ESCALATORS)
    return round(cert_count / word_count, 6)


def track_qualifications(
    variants_by_date: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Track how qualification language changes across the claim genealogy timeline.

    Args:
        variants_by_date: List of variant dicts sorted by date, each containing:
            - variant_id, text, source_label, date, similarity_to_seed

    Returns:
        Dict with:
            - timeline: list of dicts with date, source, hedging_ratio,
                        certainty_score, hedging_count, certainty_count
            - qualification_deaths: list of events where hedging dropped to 0
            - overall_trend: str (increasing/decreasing/stable)
            - summary_stats: dict
    """
    timeline: list[dict[str, Any]] = []
    qualification_deaths: list[dict[str, Any]] = []
    prev_hedging = None

    for var in variants_by_date:
        text = var["text"]
        hedge_count = _count_matches(text, HEDGING_WORDS)
        cert_count = _count_matches(text, CERTAINTY_ESCALATORS)
        hedging_ratio = _compute_hedging_ratio(text)
        certainty_score = _compute_certainty_score(text)

        # Detect qualification death: hedging was present, now drops to 0
        if prev_hedging is not None and prev_hedging > 0 and hedging_ratio == 0:
            qualification_deaths.append(
                {
                    "variant_id": var["variant_id"],
                    "source_label": var["source_label"],
                    "date": str(var["date"]),
                    "previous_hedging": prev_hedging,
                    "text_preview": text[:120],
                }
            )

        timeline.append(
            {
                "variant_id": var["variant_id"],
                "source_label": var["source_label"],
                "date": str(var["date"]),
                "hedging_ratio": hedging_ratio,
                "certainty_score": certainty_score,
                "hedging_count": hedge_count,
                "certainty_count": cert_count,
                "text_preview": text[:100],
            }
        )

        prev_hedging = hedging_ratio

    # Determine overall trend
    if len(timeline) >= 2:
        first_half = timeline[: len(timeline) // 2]
        second_half = timeline[len(timeline) // 2 :]
        avg_first = sum(t["hedging_ratio"] for t in first_half) / max(1, len(first_half))
        avg_second = sum(t["hedging_ratio"] for t in second_half) / max(1, len(second_half))

        if avg_second < avg_first * 0.7:
            trend = "decreasing"
        elif avg_second > avg_first * 1.3:
            trend = "increasing"
        else:
            trend = "stable"
    else:
        trend = "insufficient_data"

    summary_stats = {
        "total_variants": len(timeline),
        "avg_hedging_ratio": round(
            sum(t["hedging_ratio"] for t in timeline) / max(1, len(timeline)), 6
        ),
        "avg_certainty_score": round(
            sum(t["certainty_score"] for t in timeline) / max(1, len(timeline)), 6
        ),
        "qualification_death_count": len(qualification_deaths),
        "max_hedging": max((t["hedging_ratio"] for t in timeline), default=0),
        "min_hedging": min((t["hedging_ratio"] for t in timeline), default=0),
    }

    return {
        "timeline": timeline,
        "qualification_deaths": qualification_deaths,
        "overall_trend": trend,
        "summary_stats": summary_stats,
    }
