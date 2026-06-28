"""
genealogy_builder.py - Builds a directed genealogy tree of claim mutations.
"""

from typing import Any

import networkx as nx
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics.pairwise import cosine_similarity


def _get_embeddings(texts: list[str]):
    """Get embeddings for a list of texts."""
    from claim_finder import load_embedder

    model = load_embedder()
    return model.encode(texts, convert_to_numpy=True)


def build_genealogy_tree(
    seed: str,
    variants: list[dict[str, Any]],
    mutations: dict[str, dict[str, Any]],
) -> nx.DiGraph:
    """
    Build a directed genealogy tree showing how a claim mutated across sources.

    Args:
        seed: The original seed claim text.
        variants: List of variant dicts from claim_finder.
        mutations: Dict mapping variant_id -> mutation analysis from mutation_analyzer.

    Returns:
        nx.DiGraph with:
            - Root node = seed claim
            - Each variant as a node
            - Directed edges from parent to child
            - Edge weight = mutation severity
    """
    G = nx.DiGraph()

    # Add root (seed) node
    G.add_node(
        "seed",
        text=seed,
        source_label="Original Claim",
        date=None,
        mutation_count=0,
        severity="none",
        similarity_to_seed=1.0,
        is_seed=True,
    )

    if not variants:
        return G

    # Build variant embeddings for parent detection
    var_texts = [v["text"] for v in variants]
    all_texts = [seed] + var_texts
    all_embeddings = _get_embeddings(all_texts)
    seed_emb = all_embeddings[0:1]
    var_embeddings = all_embeddings[1:]

    # Sort variants by date for chronological parent assignment
    sorted_variants = sorted(variants, key=lambda v: (v["date"], -v["similarity_to_seed"]))

    # Track embeddings of processed nodes for parent matching
    processed_ids = ["seed"]
    processed_embeddings = [seed_emb[0]]

    for var in sorted_variants:
        vid = var["variant_id"]
        var_idx = next(
            i for i, v in enumerate(variants) if v["variant_id"] == vid
        )
        var_emb = var_embeddings[var_idx]

        # Find most similar EARLIER variant (or seed)
        best_parent = "seed"
        best_sim = -1.0

        for pid, pemb in zip(processed_ids, processed_embeddings):
            if pid == vid:
                continue
            # Check date constraint: parent must be earlier or same date
            if pid != "seed":
                parent_var = next(
                    (v for v in variants if v["variant_id"] == pid), None
                )
                if parent_var and parent_var["date"] > var["date"]:
                    continue
                sim = float(cosine_similarity([var_emb], [pemb])[0][0])
            else:
                sim = var["similarity_to_seed"]

            if sim > best_sim:
                best_sim = sim
                best_parent = pid

        # Get mutation info for this variant
        mut_info = mutations.get(vid, {"mutations": [], "severity": "low", "key_changes": []})

        # Add node
        G.add_node(
            vid,
            text=var["text"],
            source_label=var["source_label"],
            date=var["date"],
            mutation_count=len(mut_info.get("mutations", [])),
            severity=mut_info.get("severity", "low"),
            similarity_to_seed=var["similarity_to_seed"],
            is_seed=False,
            mutations=mut_info.get("mutations", []),
            key_changes=mut_info.get("key_changes", []),
        )

        # Edge weight = semantic distance (1 - similarity)
        edge_weight = round(1.0 - best_sim, 4)
        G.add_edge(
            best_parent, vid,
            weight=edge_weight,
            mutation_types=mut_info.get("mutations", []),
        )

        processed_ids.append(vid)
        processed_embeddings.append(var_emb)

    return G


def to_plotly_tree(G: nx.DiGraph) -> go.Figure:
    """
    Render genealogy tree as an interactive Plotly figure.

    Node color = severity (green -> yellow -> red)
    Node size = number of downstream descendants
    Hover = variant text + mutations
    """
    if len(G.nodes) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No genealogy data", showarrow=False)
        return fig

    # Use spring layout for hierarchical feel
    pos = nx.spring_layout(G, k=2.0, iterations=50, seed=42)

    # Severity color map
    severity_colors = {
        "none": "#B5FF6F",    # lime green for seed
        "low": "#7FFF7F",
        "medium": "#FFD700",
        "high": "#FF8C00",
        "critical": "#FF3333",
    }

    # Calculate descendant count for node sizing
    descendant_count = {}
    for node in G.nodes:
        descendant_count[node] = len(nx.descendants(G, node)) + 1

    # Edge traces
    edge_x = []
    edge_y = []
    for edge in G.edges:
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(width=1.5, color="#4A4A6A"),
        hoverinfo="none",
    )

    # Arrow annotations for directed edges
    arrow_annotations = []
    for edge in G.edges:
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_data = G.edges[edge]
        arrow_annotations.append(
            dict(
                ax=x0, ay=y0,
                x=x1, y=y1,
                xref="x", yref="y",
                axref="x", ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.5,
                arrowcolor="#4A4A6A",
            )
        )

    # Node traces
    node_x = []
    node_y = []
    node_colors = []
    node_sizes = []
    node_texts = []
    node_hover = []

    for node in G.nodes:
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        data = G.nodes[node]
        severity = data.get("severity", "low")
        node_colors.append(severity_colors.get(severity, "#B5FF6F"))

        size = max(15, min(50, descendant_count[node] * 12))
        node_sizes.append(size)

        label = data.get("source_label", "Unknown")
        node_texts.append(label)

        # Hover text
        text_preview = data.get("text", "")[:150]
        mutations_list = data.get("mutations", [])
        changes = data.get("key_changes", [])
        hover = (
            f"<b>{label}</b><br>"
            f"<i>Similarity: {data.get('similarity_to_seed', 0):.2f}</i><br><br>"
            f"{text_preview}...<br><br>"
        )
        if mutations_list:
            hover += f"<b>Mutations:</b> {', '.join(mutations_list)}<br>"
        if changes:
            hover += f"<b>Changes:</b><br>" + "<br>".join(f"  • {c}" for c in changes)
        node_hover.append(hover)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=2, color="#1a1a2e"),
            opacity=0.9,
        ),
        text=node_texts,
        textposition="top center",
        textfont=dict(size=9, color="#B5FF6F", family="JetBrains Mono"),
        hovertext=node_hover,
        hoverinfo="text",
        hoverlabel=dict(
            bgcolor="#1a1a2e",
            bordercolor="#B5FF6F",
            font=dict(color="#E0E0E0", family="JetBrains Mono", size=11),
        ),
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=dict(
                text="Claim Genealogy Tree",
                font=dict(color="#B5FF6F", family="JetBrains Mono", size=18),
            ),
            showlegend=False,
            hovermode="closest",
            margin=dict(b=30, l=30, r=30, t=60),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="#06060F",
            paper_bgcolor="#06060F",
            font=dict(color="#E0E0E0", family="JetBrains Mono"),
            annotations=arrow_annotations,
        ),
    )

    # Add severity legend
    for sev, color in severity_colors.items():
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                name=sev.capitalize(),
                showlegend=True,
                hoverinfo="none",
            )
        )

    return fig
