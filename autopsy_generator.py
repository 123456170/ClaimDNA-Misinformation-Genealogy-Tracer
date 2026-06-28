"""
autopsy_generator.py - Generates an investigative misinformation autopsy report using Gemini.
"""

from typing import Any

import streamlit as st

try:
    import google.generativeai as genai
    _HAS_GENAI = True
except ImportError:
    _HAS_GENAI = False


def _build_genealogy_summary(genealogy_data: dict[str, Any]) -> str:
    """Build a text summary of the genealogy tree."""
    lines = []
    for vid, info in genealogy_data.items():
        source = info.get("source_label", "Unknown")
        text = info.get("text", "")[:120]
        mutations = info.get("mutations", [])
        date = info.get("date", "unknown")
        mut_str = f" | Mutations: {', '.join(mutations)}" if mutations else ""
        lines.append(f"- [{date}] {source}: \"{text}...\"{mut_str}")
    return "\n".join(lines) if lines else "No genealogy data available."


def _build_mutation_summary(all_mutations: dict[str, dict]) -> str:
    """Build a text summary of all mutations detected."""
    lines = []
    for vid, mut in all_mutations.items():
        mutation_types = mut.get("mutations", [])
        changes = mut.get("key_changes", [])
        severity = mut.get("severity", "low")
        if mutation_types:
            lines.append(f"- Variant {vid} ({severity}): {', '.join(mutation_types)}")
            for c in changes:
                lines.append(f"    -> {c}")
    return "\n".join(lines) if lines else "No mutations detected."


def _build_qualification_summary(qual_tracking: dict[str, Any]) -> str:
    """Build a text summary of qualification tracking."""
    timeline = qual_tracking.get("timeline", [])
    deaths = qual_tracking.get("qualification_deaths", [])
    trend = qual_tracking.get("overall_trend", "unknown")

    lines = [f"Overall hedging trend: {trend}"]
    for t in timeline:
        lines.append(
            f"- [{t['date']}] {t['source_label']}: "
            f"hedging_ratio={t['hedging_ratio']:.4f}, "
            f"certainty={t['certainty_score']:.4f}"
        )
    if deaths:
        lines.append("\nQualification Death Events:")
        for d in deaths:
            lines.append(
                f"  !! [{d['date']}] {d['source_label']}: "
                f"hedging dropped from {d['previous_hedging']:.4f} to 0"
            )
    return "\n".join(lines)


def generate_autopsy(
    seed: str,
    variants: list[dict[str, Any]],
    genealogy: dict[str, Any],
    mutations: dict[str, dict],
    qual_tracking: dict[str, Any],
    api_key: str,
) -> str:
    """
    Generate a comprehensive misinformation autopsy report using Google Gemini.

    Args:
        seed: Original seed claim.
        variants: List of variant dicts.
        genealogy: Genealogy tree data.
        mutations: Mutation analysis results.
        qual_tracking: Qualification tracking results.
        api_key: Google Gemini API key.

    Returns:
        str: Full investigative autopsy report.
    """
    if not api_key or not _HAS_GENAI:
        return _generate_local_autopsy(seed, variants, genealogy, mutations, qual_tracking)

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
    except Exception as e:
        return f"Error configuring Gemini: {e}\n\n{_generate_local_autopsy(seed, variants, genealogy, mutations, qual_tracking)}"

    n = len(variants)
    genealogy_summary = _build_genealogy_summary(genealogy)
    mutation_summary = _build_mutation_summary(mutations)
    qual_summary = _build_qualification_summary(qual_tracking)

    prompt = f"""You are a senior fact-checker at a major investigative journalism outlet.
You have traced the evolution of a claim across {n} sources.

Original seed claim: {seed}

Variant genealogy:
{genealogy_summary}

Mutations detected:
{mutation_summary}

Qualification tracking:
{qual_summary}

Write a misinformation autopsy report covering:
1. ORIGIN ANALYSIS: What kernel of truth (if any) does the seed contain?
2. MUTATION MAP: Step-by-step how the claim changed at each retelling
3. KEY DISTORTIONS: The 3 most dangerous mutations introduced
4. QUALIFICATION DEATH: When and where did hedging language disappear?
5. AMPLIFICATION PATTERN: How did numerical/scope claims inflate?
6. VERDICT: Classify as: Fabricated / Exaggerated / Decontextualised / Misleading Framing / Mostly Accurate

Format as an investigative report with section headers. Be thorough and analytical."""

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating report: {e}\n\n{_generate_local_autopsy(seed, variants, genealogy, mutations, qual_tracking)}"


def _generate_local_autopsy(
    seed: str,
    variants: list[dict[str, Any]],
    genealogy: dict[str, Any],
    mutations: dict[str, dict],
    qual_tracking: dict[str, Any],
) -> str:
    """Generate a local autopsy report without API (fallback)."""
    n = len(variants)

    # Collect all mutation types
    all_mutation_types: list[str] = []
    for mut in mutations.values():
        all_mutation_types.extend(mut.get("mutations", []))

    # Classify verdict
    mutation_count = len(all_mutation_types)
    has_negation = "negation_flip" in all_mutation_types
    has_fabrication = "source_fabrication" in all_mutation_types
    has_inflation = "inflation" in all_mutation_types
    qual_deaths = qual_tracking.get("qualification_deaths", [])

    if has_negation and has_fabrication:
        verdict = "Fabricated"
    elif has_fabrication or mutation_count > 5:
        verdict = "Exaggerated"
    elif has_inflation:
        verdict = "Decontextualised"
    elif mutation_count > 2:
        verdict = "Misleading Framing"
    else:
        verdict = "Mostly Accurate"

    # Build report
    report = f"""# MISINFORMATION AUTOPSY REPORT

## CLAIMDNA FORENSIC ANALYSIS
**Seed Claim:** "{seed}"
**Sources Analyzed:** {n}
**Total Mutations Detected:** {mutation_count}

---

## 1. ORIGIN ANALYSIS

The original seed claim states: "{seed}"

This claim was traced across {n} source variants. The claim genealogy reveals
{"significant mutation patterns" if mutation_count > 3 else "relatively stable transmission"}
across the analyzed sources.

## 2. MUTATION MAP

The following mutations were detected across the claim's evolution:

"""
    for vid, mut in mutations.items():
        changes = mut.get("key_changes", [])
        severity = mut.get("severity", "low")
        if changes:
            report += f"**{vid}** (Severity: {severity.upper()}):\n"
            for c in changes:
                report += f"  - {c}\n"
            report += "\n"

    report += f"""## 3. KEY DISTORTIONS

"""
    # Top 3 most severe mutations
    sorted_muts = sorted(
        mutations.items(),
        key=lambda x: {"critical": 4, "high": 3, "medium": 2, "low": 1}.get(
            x[1].get("severity", "low"), 0
        ),
        reverse=True,
    )

    for i, (vid, mut) in enumerate(sorted_muts[:3], 1):
        changes = mut.get("key_changes", ["No specific changes documented"])
        report += f"**Distortion {i}** ({vid}):\n"
        report += f"  {changes[0] if changes else 'N/A'}\n\n"

    report += f"""## 4. QUALIFICATION DEATH

Hedging language trend: {qual_tracking.get('overall_trend', 'unknown')}

"""
    if qual_deaths:
        report += "**CRITICAL: Qualification death events detected:**\n\n"
        for d in qual_deaths:
            report += (
                f"- **[{d['date']}]** {d['source_label']}: "
                f"Hedging dropped from {d['previous_hedging']:.4f} to 0\n"
            )
    else:
        report += "No qualification death events were detected in the analyzed variants.\n"

    report += f"""
## 5. AMPLIFICATION PATTERN

"""
    if has_inflation:
        report += "Numerical inflation was detected across the claim genealogy. "
        report += "Numbers were increased in retellings, exaggerating the original claims.\n"
    else:
        report += "No significant numerical amplification was detected.\n"

    scope_expansions = sum(1 for m in all_mutation_types if m == "scope_expansion")
    if scope_expansions:
        report += f"\nScope expansion detected {scope_expansions} time(s) — "
        report += "claims were broadened from specific to general.\n"

    report += f"""
## 6. VERDICT

### Classification: **{verdict.upper()}**

Based on the forensic analysis of {n} claim variants across the source genealogy,
with {mutation_count} mutations detected and {len(qual_deaths)} qualification death events,
this claim is classified as **{verdict}**.

---

*Report generated by ClaimDNA - Misinformation Genealogy Tracer*
"""
    return report
