"""
claim_finder.py - Finds claim variants across sources using semantic similarity.
"""

from typing import Any

import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_resource
def load_embedder():
    """Load SentenceTransformer model (cached)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def find_claim_variants(
    seed_claim: str,
    all_sources: list[dict[str, Any]],
    threshold: float = 0.65,
) -> list[dict[str, Any]]:
    """
    Find all sentences across sources that are semantically similar to the seed claim.

    Args:
        seed_claim: The original claim text to trace.
        all_sources: Processed sources from source_ingester.
        threshold: Minimum cosine similarity to consider a match.

    Returns:
        List of variant dicts sorted by similarity (descending):
            - variant_id, source_id, source_label, text,
              similarity_to_seed, date
    """
    model = load_embedder()

    # Embed seed claim
    seed_embedding = model.encode([seed_claim], convert_to_numpy=True)

    # Collect all sentences with metadata
    all_sentences: list[str] = []
    sentence_meta: list[dict[str, Any]] = []

    for src in all_sources:
        for sent_idx, sent in enumerate(src["sentences"]):
            all_sentences.append(sent)
            sentence_meta.append(
                {
                    "source_id": src["source_id"],
                    "source_label": src["label"],
                    "date": src["date"],
                    "sent_idx": sent_idx,
                }
            )

    if not all_sentences:
        return []

    # Embed all sentences
    sentence_embeddings = model.encode(all_sentences, convert_to_numpy=True)

    # Compute cosine similarity
    sims = cosine_similarity(seed_embedding, sentence_embeddings)[0]

    # Collect variants above threshold
    variants: list[dict[str, Any]] = []
    for i, sim_score in enumerate(sims):
        if sim_score >= threshold:
            meta = sentence_meta[i]
            variants.append(
                {
                    "variant_id": f"var_{meta['source_id']}_{meta['sent_idx']:04d}",
                    "source_id": meta["source_id"],
                    "source_label": meta["source_label"],
                    "text": all_sentences[i],
                    "similarity_to_seed": float(round(sim_score, 4)),
                    "date": meta["date"],
                }
            )

    # Sort by similarity descending
    variants.sort(key=lambda v: v["similarity_to_seed"], reverse=True)

    return variants


def detect_chain_of_whispers(
    variants: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Detect cases where a variant in source B is more similar to source A's
    variant than to the original seed claim (indicates B likely copied from A).

    Returns:
        List of chain-of-whispers events:
            - child_variant_id, parent_variant_id, parent_source,
              child_source, inter_similarity, seed_similarity
    """
    if len(variants) < 2:
        return []

    model = load_embedder()

    # Embed all variants
    texts = [v["text"] for v in variants]
    embeddings = model.encode(texts, convert_to_numpy=True)

    # Pairwise similarity matrix
    sim_matrix = cosine_similarity(embeddings)

    chains: list[dict[str, Any]] = []

    for i, var_i in enumerate(variants):
        for j, var_j in enumerate(variants):
            if i == j:
                continue
            # Check if j is from a different source and later/same date
            if var_j["source_id"] == var_i["source_id"]:
                continue
            if var_j["date"] < var_i["date"]:
                continue

            inter_sim = float(sim_matrix[i][j])
            # If j is more similar to i than to the seed
            if inter_sim > var_j["similarity_to_seed"] and inter_sim > 0.75:
                chains.append(
                    {
                        "child_variant_id": var_j["variant_id"],
                        "parent_variant_id": var_i["variant_id"],
                        "parent_source": var_i["source_label"],
                        "child_source": var_j["source_label"],
                        "inter_similarity": round(inter_sim, 4),
                        "seed_similarity": var_j["similarity_to_seed"],
                    }
                )

    return chains
