"""
source_ingester.py - Ingests and preprocesses source articles for claim tracing.
"""

import re
from datetime import datetime
from typing import Any

import nltk
from nltk.tokenize import sent_tokenize

# Ensure NLTK data is downloaded
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _count_words(text: str) -> int:
    """Count words in text."""
    return len(re.findall(r"\b\w+\b", text))


def ingest_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Ingest and preprocess a list of source articles.

    Args:
        sources: List of dicts with keys:
            - label: str (source name / outlet)
            - text: str (full article text)
            - date_str: str (ISO date string YYYY-MM-DD)
            - url_optional: str (optional URL)

    Returns:
        List of processed source dicts:
            - source_id: str
            - label: str
            - date: datetime.date
            - url: str
            - sentences: list[str]
            - word_count: int
    """
    processed = []

    for idx, src in enumerate(sources):
        label = src.get("label", f"Source {idx + 1}")
        raw_text = src.get("text", "")
        date_str = src.get("date_str", "")
        url = src.get("url_optional", "")

        cleaned = _clean_text(raw_text)
        sentences = sent_tokenize(cleaned)
        # Filter out very short fragments
        sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

        try:
            parsed_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            parsed_date = datetime.now().date()

        processed.append(
            {
                "source_id": f"src_{idx:03d}",
                "label": label,
                "date": parsed_date,
                "url": url,
                "sentences": sentences,
                "word_count": _count_words(cleaned),
            }
        )

    return processed
