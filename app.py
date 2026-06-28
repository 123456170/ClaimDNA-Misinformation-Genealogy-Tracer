"""
ClaimDNA - Misinformation Genealogy Tracer
Streamlit app for tracing how claims mutate across sources.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, timedelta
import json

from source_ingester import ingest_sources
from claim_finder import find_claim_variants, detect_chain_of_whispers
from mutation_analyzer import analyze_mutation
from genealogy_builder import build_genealogy_tree, to_plotly_tree
from qualification_tracker import track_qualifications
from autopsy_generator import generate_autopsy

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClaimDNA - Misinformation Genealogy Tracer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Theme ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'JetBrains Mono', monospace;
    }

    .stApp {
        background-color: #06060F;
        color: #E0E0E0;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
    }

    h1, h2, h3, h4, h5 {
        color: #B5FF6F !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stDateInput > div > div > input {
        background-color: #0D0D1A;
        border: 1px solid #2A2A4A;
        color: #E0E0E0;
        font-family: 'JetBrains Mono', monospace;
    }

    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: #B5FF6F;
        box-shadow: 0 0 0 1px #B5FF6F33;
    }

    .stButton > button {
        background-color: #B5FF6F;
        color: #06060F;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1.5rem;
    }

    .stButton > button:hover {
        background-color: #C8FF8A;
        color: #06060F;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #0D0D1A;
        border: 1px solid #2A2A4A;
        color: #8A8AAA;
        font-family: 'JetBrains Mono', monospace;
        padding: 8px 16px;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1A1A2E !important;
        color: #B5FF6F !important;
        border-color: #B5FF6F !important;
    }

    .stDataFrame {
        border: 1px solid #2A2A4A;
    }

    .metric-card {
        background: linear-gradient(135deg, #0D0D1A 0%, #1A1A2E 100%);
        border: 1px solid #2A2A4A;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }

    .metric-card .value {
        font-size: 28px;
        font-weight: 700;
        color: #B5FF6F;
    }

    .metric-card .label {
        font-size: 11px;
        color: #8A8AAA;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .verdict-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 2px;
    }

    .verdict-fabricated { background: #FF3333; color: white; }
    .verdict-exaggerated { background: #FF8C00; color: white; }
    .verdict-decontextualised { background: #FFD700; color: #06060F; }
    .verdict-misleading { background: #FFAA00; color: #06060F; }
    .verdict-accurate { background: #B5FF6F; color: #06060F; }

    .source-card {
        background: #0D0D1A;
        border: 1px solid #2A2A4A;
        border-radius: 6px;
        padding: 12px;
        margin: 4px 0;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #2A2A4A;
        background: #0D0D1A;
    }

    .stProgress > div > div > div {
        background-color: #B5FF6F;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session State Init ───────────────────────────────────────────────────────
if "sources" not in st.session_state:
    st.session_state.sources = []
if "results" not in st.session_state:
    st.session_state.results = None
if "num_sources" not in st.session_state:
    st.session_state.num_sources = 2


# ── Helper Functions ─────────────────────────────────────────────────────────
def render_metric(value, label):
    return f"""
    <div class="metric-card">
        <div class="value">{value}</div>
        <div class="label">{label}</div>
    </div>
    """


def severity_color(sev):
    colors = {
        "none": "#B5FF6F", "low": "#7FFF7F", "medium": "#FFD700",
        "high": "#FF8C00", "critical": "#FF3333",
    }
    return colors.get(sev, "#8A8AAA")


def verdict_class(verdict):
    v = verdict.lower().replace(" ", "")
    mapping = {
        "fabricated": "verdict-fabricated",
        "exaggerated": "verdict-exaggerated",
        "decontextualised": "verdict-decontextualised",
        "misleadingframing": "verdict-misleading",
        "mostlyaccurate": "verdict-accurate",
    }
    return mapping.get(v, "verdict-exaggerated")


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🧬 ClaimDNA")
    st.markdown("*Misinformation Genealogy Tracer*")
    st.markdown("---")
    st.markdown("Trace how claims mutate across sources using NLP semantic analysis.")
    st.markdown("---")

    api_key = st.text_input(
        "🔑 Gemini API Key (optional)",
        type="password",
        help="For AI-generated autopsy reports. Falls back to local analysis if not provided.",
    )

    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.3,
        max_value=0.95,
        value=0.65,
        step=0.05,
        help="Minimum cosine similarity to consider a sentence as a claim variant.",
    )

    st.markdown("---")
    st.markdown(
        "<small>Powered by sentence-transformers, "
        "spaCy, NetworkX & Plotly</small>",
        unsafe_allow_html=True,
    )


# ── Main Header ──────────────────────────────────────────────────────────────
st.markdown("# 🧬 ClaimDNA — Misinformation Genealogy Tracer")
st.markdown(
    "*Forensic tracing of claim mutations across sources — "
    "detect distortions, track qualification death, and generate investigative autopsy reports.*"
)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Seed Claim Input
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("### Step 1 — Enter Seed Claim")
seed_claim = st.text_area(
    "Paste the original claim to trace:",
    height=100,
    placeholder="e.g., 'A new study reveals that 50% of remote workers are 50% less productive than office workers, according to Stanford research.'",
)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Add Sources
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### Step 2 — Add Sources")

col_ctrl1, col_ctrl2 = st.columns([1, 1])
with col_ctrl1:
    if st.button("➕ Add another source"):
        if st.session_state.num_sources < 10:
            st.session_state.num_sources += 1
            st.rerun()

with col_ctrl2:
    if st.button("➖ Remove last source"):
        if st.session_state.num_sources > 2:
            st.session_state.num_sources -= 1
            st.rerun()

st.markdown(f"*{st.session_state.num_sources} source(s) configured*")

source_inputs = []
for i in range(st.session_state.num_sources):
    with st.expander(f"📰 Source {i + 1}", expanded=(i < 2)):
        col_a, col_b = st.columns([2, 1])
        with col_a:
            label = st.text_input(
                "Source label",
                key=f"label_{i}",
                value=f"Source {i + 1}",
                placeholder="e.g., The Daily News",
            )
        with col_b:
            src_date = st.date_input(
                "Publication date",
                key=f"date_{i}",
                value=date.today() - timedelta(days=i * 3),
            )

        text = st.text_area(
            "Article text",
            key=f"text_{i}",
            height=150,
            placeholder="Paste the full article text here...",
        )
        url = st.text_input(
            "URL (optional)",
            key=f"url_{i}",
            placeholder="https://...",
        )

        if text.strip():
            source_inputs.append(
                {
                    "label": label,
                    "text": text,
                    "date_str": src_date.strftime("%Y-%m-%d"),
                    "url_optional": url,
                }
            )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Trace Pipeline
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")

if st.button("🔬 Trace Claim Genealogy", type="primary", use_container_width=True):
    if not seed_claim.strip():
        st.error("Please enter a seed claim to trace.")
        st.stop()
    if len(source_inputs) < 2:
        st.error("Please add at least 2 sources with text content.")
        st.stop()

    st.session_state.results = None
    progress_bar = st.progress(0, text="Initializing pipeline...")

    # Stage 1: Ingest sources
    progress_bar.progress(10, text="📥 Ingesting sources...")
    processed_sources = ingest_sources(source_inputs)

    # Stage 2: Find claim variants
    progress_bar.progress(30, text="🔍 Finding claim variants (embedding sentences)...")
    variants = find_claim_variants(seed_claim, processed_sources, threshold=threshold)

    # Stage 3: Detect chains of whispers
    progress_bar.progress(45, text="🔗 Detecting chain-of-whispers patterns...")
    chains = detect_chain_of_whispers(variants)

    # Stage 4: Analyze mutations
    progress_bar.progress(55, text="🧬 Analyzing mutations...")
    all_mutations = {}
    for var in variants:
        mut = analyze_mutation(seed_claim, var["text"])
        all_mutations[var["variant_id"]] = mut

    # Stage 5: Build genealogy tree
    progress_bar.progress(70, text="🌳 Building genealogy tree...")
    G = build_genealogy_tree(seed_claim, variants, all_mutations)

    # Stage 6: Track qualifications
    progress_bar.progress(80, text="📊 Tracking qualification language...")
    variants_by_date = sorted(variants, key=lambda v: (v["date"], v["source_label"]))
    qual_tracking = track_qualifications(variants_by_date)

    # Stage 7: Generate autopsy
    progress_bar.progress(90, text="📝 Generating autopsy report...")
    genealogy_data = {}
    for node in G.nodes:
        genealogy_data[node] = dict(G.nodes[node])
        # Convert date objects to strings for serialization
        if genealogy_data[node].get("date"):
            genealogy_data[node]["date"] = str(genealogy_data[node]["date"])

    autopsy_report = generate_autopsy(
        seed_claim, variants, genealogy_data, all_mutations, qual_tracking, api_key
    )

    progress_bar.progress(100, text="✅ Pipeline complete!")

    st.session_state.results = {
        "variants": variants,
        "chains": chains,
        "mutations": all_mutations,
        "genealogy_graph": G,
        "qual_tracking": qual_tracking,
        "autopsy_report": autopsy_report,
        "processed_sources": processed_sources,
        "genealogy_data": genealogy_data,
    }


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.results:
    R = st.session_state.results
    variants = R["variants"]
    chains = R["chains"]
    mutations = R["mutations"]
    G = R["genealogy_graph"]
    qual_tracking = R["qual_tracking"]
    autopsy_report = R["autopsy_report"]

    # Summary metrics
    st.markdown("---")
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.metric("Variants Found", len(variants))
    with mc2:
        total_muts = sum(len(m.get("mutations", [])) for m in mutations.values())
        st.metric("Total Mutations", total_muts)
    with mc3:
        st.metric("Chain-of-Whispers", len(chains))
    with mc4:
        qd = qual_tracking.get("qualification_deaths", [])
        st.metric("Qualification Deaths", len(qd))

    st.markdown("---")

    # ── Tab Layout ───────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📋 Claim Variants Found",
            "🌳 Genealogy Tree",
            "🧬 Mutation Breakdown",
            "📉 Qualification Tracker",
            "📝 Misinformation Autopsy",
        ]
    )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 1: Claim Variants Found
    # ══════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("### Claim Variants Found")
        st.markdown(
            f"Found **{len(variants)}** sentences semantically similar to the seed claim "
            f"(threshold: {threshold})"
        )

        if not variants:
            st.warning("No variants found. Try lowering the similarity threshold.")
        else:
            # Source color map
            source_labels = list(set(v["source_label"] for v in variants))
            source_colors = px.colors.qualitative.Set2[:len(source_labels)]
            color_map = dict(zip(source_labels, source_colors))

            for i, var in enumerate(variants):
                with st.container():
                    col_sim, col_text = st.columns([1, 5])
                    with col_sim:
                        st.markdown(
                            f"<span style='color:{color_map.get(var['source_label'], '#B5FF6F')}; "
                            f"font-weight:700; font-size:13px;'>{var['source_label']}</span>",
                            unsafe_allow_html=True,
                        )
                        st.progress(var["similarity_to_seed"])
                        st.caption(f"{var['similarity_to_seed']:.2f} similarity")
                    with col_text:
                        st.markdown(f"> {var['text']}")
                        st.caption(f"📅 {var['date']}")
                    st.divider()

            # Chain of Whispers section
            if chains:
                st.markdown("### 🔗 Chain of Whispers Detected")
                st.markdown(
                    "*These patterns suggest a source copied from another source "
                    "rather than the original.*"
                )
                for chain in chains:
                    st.markdown(
                        f"**{chain['child_source']}** appears to have copied from "
                        f"**{chain['parent_source']}** "
                        f"(inter-similarity: {chain['inter_similarity']:.2f}, "
                        f"seed-similarity: {chain['seed_similarity']:.2f})"
                    )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 2: Genealogy Tree
    # ══════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("### Genealogy Tree")
        st.markdown(
            "Interactive network showing how the claim mutated across sources. "
            "Node color indicates severity (green → yellow → red)."
        )

        if len(G.nodes) <= 1:
            st.warning("Insufficient variants to build a genealogy tree.")
        else:
            fig = to_plotly_tree(G)
            st.plotly_chart(fig, use_container_width=True)

            # Node details
            st.markdown("#### Node Details")
            for node in G.nodes:
                data = G.nodes[node]
                if data.get("is_seed"):
                    continue
                with st.expander(
                    f"📌 {data.get('source_label', 'Unknown')} — "
                    f"Severity: {data.get('severity', 'low').upper()}"
                ):
                    st.markdown(f"**Text:** {data.get('text', 'N/A')}")
                    muts = data.get("mutations", [])
                    if muts:
                        st.markdown(f"**Mutations:** {', '.join(muts)}")
                    changes = data.get("key_changes", [])
                    if changes:
                        for c in changes:
                            st.markdown(f"- {c}")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 3: Mutation Breakdown
    # ══════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("### Mutation Breakdown")

        if not mutations:
            st.warning("No mutations detected.")
        else:
            # Build stacked bar chart data
            mutation_type_counts: dict[str, dict[str, int]] = {}
            for vid, mut in mutations.items():
                # Find source label for this variant
                var_data = next(
                    (v for v in variants if v["variant_id"] == vid), None
                )
                source = var_data["source_label"] if var_data else vid
                if source not in mutation_type_counts:
                    mutation_type_counts[source] = {}
                for mt in mut.get("mutations", []):
                    mutation_type_counts[source][mt] = (
                        mutation_type_counts[source].get(mt, 0) + 1
                    )

            if mutation_type_counts:
                # Create stacked bar data
                all_types = sorted(
                    set(
                        mt
                        for counts in mutation_type_counts.values()
                        for mt in counts
                    )
                )
                sources_list = list(mutation_type_counts.keys())

                fig_bar = go.Figure()
                for mt in all_types:
                    values = [
                        mutation_type_counts[s].get(mt, 0) for s in sources_list
                    ]
                    fig_bar.add_trace(
                        go.Bar(
                            x=sources_list,
                            y=values,
                            name=mt.replace("_", " ").title(),
                        )
                    )

                fig_bar.update_layout(
                    barmode="stack",
                    title="Mutation Types per Source",
                    xaxis_title="Source",
                    yaxis_title="Count",
                    plot_bgcolor="#06060F",
                    paper_bgcolor="#06060F",
                    font=dict(color="#E0E0E0", family="JetBrains Mono"),
                    legend=dict(
                        bgcolor="#0D0D1A",
                        bordercolor="#2A2A4A",
                        font=dict(color="#E0E0E0"),
                    ),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # Detailed mutation table
            st.markdown("#### Detailed Mutations")
            for vid, mut in mutations.items():
                var_data = next(
                    (v for v in variants if v["variant_id"] == vid), None
                )
                if not var_data:
                    continue

                sev = mut.get("severity", "low")
                sev_col = severity_color(sev)

                with st.expander(
                    f"🔴 **{var_data['source_label']}** — "
                    f"Severity: {sev.upper()} | "
                    f"Diff Ratio: {mut.get('diff_ratio', 0):.2f}"
                ):
                    st.markdown(f"**Variant Text:**\n> {var_data['text']}")

                    changes = mut.get("key_changes", [])
                    if changes:
                        st.markdown("**Key Changes:**")
                        for c in changes:
                            st.markdown(f"- {c}")

                    added = mut.get("words_added", [])
                    removed = mut.get("words_removed", [])
                    if added or removed:
                        col_a, col_r = st.columns(2)
                        with col_a:
                            st.markdown(
                                f"**Words Added:** "
                                f"<span style='color:#B5FF6F;'>{', '.join(added[:10])}</span>",
                                unsafe_allow_html=True,
                            )
                        with col_r:
                            st.markdown(
                                f"**Words Removed:** "
                                f"<span style='color:#FF6B6B;'>{', '.join(removed[:10])}</span>",
                                unsafe_allow_html=True,
                            )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 4: Qualification Tracker
    # ══════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("### Qualification Tracker")
        st.markdown(
            "Track how hedging language (allegedly, reportedly, may...) "
            "disappears across the claim genealogy."
        )

        timeline = qual_tracking.get("timeline", [])
        deaths = qual_tracking.get("qualification_deaths", [])

        if not timeline:
            st.warning("No qualification data available.")
        else:
            # Line chart
            dates = [t["date"] for t in timeline]
            hedging = [t["hedging_ratio"] for t in timeline]
            certainty = [t["certainty_score"] for t in timeline]
            labels = [t["source_label"] for t in timeline]

            fig_qual = go.Figure()

            fig_qual.add_trace(
                go.Scatter(
                    x=dates,
                    y=hedging,
                    mode="lines+markers",
                    name="Hedging Ratio",
                    line=dict(color="#B5FF6F", width=2),
                    marker=dict(size=8, color="#B5FF6F"),
                    hovertemplate="<b>%{x}</b><br>Hedging: %{y:.4f}<extra></extra>",
                )
            )

            fig_qual.add_trace(
                go.Scatter(
                    x=dates,
                    y=certainty,
                    mode="lines+markers",
                    name="Certainty Score",
                    line=dict(color="#FF8C00", width=2),
                    marker=dict(size=8, color="#FF8C00"),
                    hovertemplate="<b>%{x}</b><br>Certainty: %{y:.4f}<extra></extra>",
                )
            )

            # Mark qualification deaths with red X
            if deaths:
                death_dates = [d["date"] for d in deaths]
                death_y = [0.0] * len(deaths)
                fig_qual.add_trace(
                    go.Scatter(
                        x=death_dates,
                        y=death_y,
                        mode="markers",
                        name="Qualification Death",
                        marker=dict(
                            size=16,
                            color="#FF3333",
                            symbol="x",
                            line=dict(width=2, color="white"),
                        ),
                        hovertemplate=(
                            "<b>QUALIFICATION DEATH</b><br>"
                            "Date: %{x}<extra></extra>"
                        ),
                    )
                )

            fig_qual.update_layout(
                title="Hedging Ratio & Certainty Score Over Time",
                xaxis_title="Date",
                yaxis_title="Ratio",
                plot_bgcolor="#06060F",
                paper_bgcolor="#06060F",
                font=dict(color="#E0E0E0", family="JetBrains Mono"),
                legend=dict(
                    bgcolor="#0D0D1A",
                    bordercolor="#2A2A4A",
                    font=dict(color="#E0E0E0"),
                ),
            )
            st.plotly_chart(fig_qual, use_container_width=True)

            # Summary stats
            stats = qual_tracking.get("summary_stats", {})
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.metric("Avg Hedging Ratio", f"{stats.get('avg_hedging_ratio', 0):.4f}")
            with sc2:
                st.metric("Avg Certainty Score", f"{stats.get('avg_certainty_score', 0):.4f}")
            with sc3:
                st.metric(
                    "Overall Trend",
                    qual_tracking.get("overall_trend", "unknown").upper(),
                )

            # Qualification death details
            if deaths:
                st.markdown("#### ⚠️ Qualification Death Events")
                for d in deaths:
                    st.markdown(
                        f"**[{d['date']}]** {d['source_label']}: "
                        f"Hedging dropped from **{d['previous_hedging']:.4f}** to **0**"
                    )
                    st.caption(d["text_preview"])

    # ══════════════════════════════════════════════════════════════════════
    # TAB 5: Misinformation Autopsy
    # ══════════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("### Misinformation Autopsy Report")

        # Extract verdict from report
        verdict = "EXAGGERATED"
        for v in ["FABRICATED", "EXAGGERATED", "DECONTEXTUALISED", "MISLEADING FRAMING", "MOSTLY ACCURATE"]:
            if v in autopsy_report.upper():
                verdict = v
                break

        vc = verdict_class(verdict)
        st.markdown(
            f'<div style="text-align:center; margin: 16px 0;">'
            f'<span class="verdict-badge {vc}">Verdict: {verdict}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # Render report
        st.markdown(autopsy_report)

        # Download buttons
        st.markdown("---")
        col_dl1, col_dl2 = st.columns(2)

        with col_dl1:
            st.download_button(
                label="📄 Download Report (Markdown)",
                data=autopsy_report,
                file_name="claimdna_autopsy_report.md",
                mime="text/markdown",
            )

        with col_dl2:
            # Export full analysis as JSON
            export_data = {
                "seed_claim": seed_claim,
                "variants_count": len(variants),
                "variants": variants,
                "mutations": {
                    k: {
                        "mutations": v["mutations"],
                        "severity": v["severity"],
                        "diff_ratio": v["diff_ratio"],
                        "key_changes": v["key_changes"],
                    }
                    for k, v in mutations.items()
                },
                "qualification_tracking": {
                    "timeline": qual_tracking["timeline"],
                    "qualification_deaths": qual_tracking["qualification_deaths"],
                    "overall_trend": qual_tracking["overall_trend"],
                },
                "verdict": verdict,
            }
            st.download_button(
                label="📊 Download Analysis (JSON)",
                data=json.dumps(export_data, indent=2, default=str),
                file_name="claimdna_analysis.json",
                mime="application/json",
            )
