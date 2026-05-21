#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any, Dict, Optional


SILVER_PREFIX_REPORT = Path("outputs/evaluation/silver_temporal_prefixes_vs_gold_report.json")
LATENT_SHIFT_REPORT = Path("outputs/evaluation/latent_temporal_shift_report.json")
LATENT_ONSET_REPORT = Path("outputs/evaluation/latent_onset_alignment_report.json")

OUTPUT_JSON = Path("outputs/evaluation/consolidated_structured_vs_latent_report.json")
OUTPUT_MD = Path("outputs/evaluation/consolidated_structured_vs_latent_report.md")


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required report: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def get_nested(obj: Dict[str, Any], *keys, default=None):
    current = obj

    for key in keys:
        if not isinstance(current, dict):
            return default

        if key not in current:
            return default

        current = current[key]

    return current


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "—"

    if isinstance(value, int):
        return str(value)

    return f"{value:.4f}"


def pct(value: Optional[float]) -> str:
    if value is None:
        return "—"

    return f"{value * 100:.1f}%"


def build_consolidated_report() -> Dict[str, Any]:
    silver = read_json(SILVER_PREFIX_REPORT)
    latent_shift = read_json(LATENT_SHIFT_REPORT)
    latent_onset = read_json(LATENT_ONSET_REPORT)

    silver_main = silver["main_metrics"]
    silver_locality_by_type = get_nested(silver, "temporal_locality", "by_intervention_type", default={})
    silver_accuracy_by_type = silver.get("accuracy_by_intervention_type", {})
    silver_accuracy_by_timestep = silver.get("accuracy_by_timestep", {})
    silver_field_accuracy = silver.get("field_accuracy", {})

    latent_overall_onset = latent_onset["overall"]
    latent_onset_by_type = latent_onset["by_intervention_type"]
    latent_shift_by_type = latent_shift["by_intervention_type"]
    latent_shift_overall = get_nested(latent_shift, "overall", "cosine_distance", default={})

    consolidated = {
        "input_reports": {
            "silver_prefix_report": str(SILVER_PREFIX_REPORT),
            "latent_shift_report": str(LATENT_SHIFT_REPORT),
            "latent_onset_report": str(LATENT_ONSET_REPORT),
        },
        "dataset_scale": {
            "prefix_rows": silver.get("shared_prefix_rows"),
            "interventions": latent_onset.get("total_interventions"),
            "latent_shift_rows": latent_shift.get("shift_rows"),
            "embedding_model": "text-embedding-3-small",
        },
        "gold_oracle_reference": {
            "description": (
                "Gold/oracle temporal structure is the reference representation. "
                "Its temporal state accuracy, locality, and onset alignment are 1.0 by construction."
            ),
            "temporal_accuracy_vs_gold": 1.0,
            "temporal_locality_score": 1.0,
            "constant_preservation_accuracy": 1.0,
            "target_change_detection_accuracy": 1.0,
            "exact_onset_alignment": 1.0,
        },
        "silver_structured_results": {
            "prefix_temporal_accuracy": silver_main.get("prefix_temporal_accuracy"),
            "static_field_accuracy": silver_main.get("static_field_accuracy"),
            "dynamic_field_accuracy": silver_main.get("dynamic_field_accuracy"),
            "target_temporal_accuracy": silver_main.get("target_temporal_accuracy"),
            "target_change_detection_accuracy": silver_main.get("target_change_detection_accuracy"),
            "constant_temporal_preservation_accuracy": silver_main.get("constant_temporal_preservation_accuracy"),
            "temporal_locality_score": silver_main.get("temporal_locality_score"),
            "field_accuracy": silver_field_accuracy,
            "accuracy_by_intervention_type": silver_accuracy_by_type,
            "accuracy_by_timestep": silver_accuracy_by_timestep,
            "locality_by_intervention_type": silver_locality_by_type,
        },
        "latent_embedding_results": {
            "overall_mean_cosine_distance": latent_shift_overall.get("mean"),
            "overall_std_cosine_distance": latent_shift_overall.get("std"),
            "exact_onset_alignment": latent_overall_onset.get("exact_alignment_accuracy"),
            "within_1_onset_alignment": latent_overall_onset.get("within_1_accuracy"),
            "within_2_onset_alignment": latent_overall_onset.get("within_2_accuracy"),
            "miss_rate": latent_overall_onset.get("miss_rate"),
            "late_rate": latent_overall_onset.get("late_rate"),
            "early_rate": latent_overall_onset.get("early_rate"),
            "mean_abs_onset_error": latent_overall_onset.get("mean_abs_onset_error"),
            "mean_gold_onset_shift": latent_overall_onset.get("mean_gold_onset_shift"),
            "mean_peak_shift": latent_overall_onset.get("mean_peak_shift"),
            "cosine_distance_by_intervention_type": latent_shift_by_type,
            "onset_by_intervention_type": latent_onset_by_type,
        },
        "headline_comparison": {
            "silver_temporal_locality_score": silver_main.get("temporal_locality_score"),
            "silver_constant_preservation_accuracy": silver_main.get("constant_temporal_preservation_accuracy"),
            "silver_target_change_detection_accuracy": silver_main.get("target_change_detection_accuracy"),
            "latent_exact_onset_alignment": latent_overall_onset.get("exact_alignment_accuracy"),
            "latent_within_1_onset_alignment": latent_overall_onset.get("within_1_accuracy"),
            "latent_miss_rate": latent_overall_onset.get("miss_rate"),
            "latent_state_change_exact_onset": get_nested(
                latent_onset_by_type,
                "state_change",
                "exact_alignment_accuracy",
            ),
            "latent_event_removal_exact_onset": get_nested(
                latent_onset_by_type,
                "event_removal",
                "exact_alignment_accuracy",
            ),
            "latent_issue_type_change_exact_onset": get_nested(
                latent_onset_by_type,
                "issue_type_change",
                "exact_alignment_accuracy",
            ),
            "latent_temporal_reorder_exact_onset": get_nested(
                latent_onset_by_type,
                "temporal_reorder",
                "exact_alignment_accuracy",
            ),
        },
        "interpretation": {
            "main_takeaway": (
                "The results support the hypothesis that dense embeddings are highly sensitive "
                "to surface semantic interventions, especially issue_type_change, but do not "
                "cleanly track causal/temporal state changes such as state_change and event_removal."
            ),
            "structured_branch_takeaway": (
                "Silver structured temporal prefixes are noisy but useful: they achieve strong "
                "temporal accuracy and preserve intervention locality well."
            ),
            "latent_branch_takeaway": (
                "Latent embeddings show uneven causal alignment: perfect onset alignment for "
                "issue_type_change, but weak exact onset alignment for state_change and event_removal."
            ),
            "important_caution": (
                "Silver structured metrics and latent embedding metrics are complementary, not identical. "
                "Silver is evaluated through explicit variable accuracy/locality, while latent embeddings "
                "are evaluated through shift magnitude and onset alignment."
            ),
        },
    }

    return consolidated


def build_markdown(report: Dict[str, Any]) -> str:
    silver = report["silver_structured_results"]
    latent = report["latent_embedding_results"]
    headline = report["headline_comparison"]

    latent_by_type = latent["onset_by_intervention_type"]
    shift_by_type = latent["cosine_distance_by_intervention_type"]
    silver_by_type = silver["locality_by_intervention_type"]

    lines = []

    lines.append("# Consolidated Structured vs Latent Results Report\n")

    lines.append("## Dataset scale\n")
    lines.append(f"- Prefix rows: **{report['dataset_scale']['prefix_rows']}**")
    lines.append(f"- Interventions: **{report['dataset_scale']['interventions']}**")
    lines.append(f"- Latent shift rows: **{report['dataset_scale']['latent_shift_rows']}**")
    lines.append(f"- Embedding model: **{report['dataset_scale']['embedding_model']}**\n")

    lines.append("## Headline comparison\n")
    lines.append("| Representation | Main measurement | Result | Interpretation |")
    lines.append("|---|---:|---:|---|")
    lines.append(
        "| Gold/oracle structured | Temporal locality | "
        f"{fmt(1.0)} | Reference upper bound by construction |"
    )
    lines.append(
        "| Silver structured | Temporal locality | "
        f"{fmt(headline['silver_temporal_locality_score'])} | Strong locality despite extraction noise |"
    )
    lines.append(
        "| Silver structured | Constant preservation | "
        f"{fmt(headline['silver_constant_preservation_accuracy'])} | Very strong preservation of unchanged variables |"
    )
    lines.append(
        "| Silver structured | Target change detection | "
        f"{fmt(headline['silver_target_change_detection_accuracy'])} | Usually detects structured intervention effects |"
    )
    lines.append(
        "| Latent embeddings | Exact onset alignment | "
        f"{fmt(headline['latent_exact_onset_alignment'])} | Only about half of intervention onsets align exactly |"
    )
    lines.append(
        "| Latent embeddings | Within-1 onset alignment | "
        f"{fmt(headline['latent_within_1_onset_alignment'])} | Better under relaxed timing, but still imperfect |"
    )
    lines.append(
        "| Latent embeddings | Miss rate | "
        f"{fmt(headline['latent_miss_rate'])} | Many causal changes are missed by the thresholded latent shift |"
    )
    lines.append("")

    lines.append("## Silver structured prefix results\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Prefix temporal accuracy | {fmt(silver['prefix_temporal_accuracy'])} |")
    lines.append(f"| Static field accuracy | {fmt(silver['static_field_accuracy'])} |")
    lines.append(f"| Dynamic field accuracy | {fmt(silver['dynamic_field_accuracy'])} |")
    lines.append(f"| Target temporal accuracy | {fmt(silver['target_temporal_accuracy'])} |")
    lines.append(f"| Target change detection accuracy | {fmt(silver['target_change_detection_accuracy'])} |")
    lines.append(f"| Constant temporal preservation accuracy | {fmt(silver['constant_temporal_preservation_accuracy'])} |")
    lines.append(f"| Temporal locality score | {fmt(silver['temporal_locality_score'])} |")
    lines.append("")

    lines.append("## Silver locality by intervention type\n")
    lines.append("| Intervention type | Target temporal accuracy | Change detection | Constant preservation | Locality score |")
    lines.append("|---|---:|---:|---:|---:|")

    for intervention_type in ["issue_type_change", "state_change", "event_removal", "temporal_reorder"]:
        metrics = silver_by_type.get(intervention_type, {})
        lines.append(
            f"| {intervention_type} | "
            f"{fmt(metrics.get('target_temporal_accuracy'))} | "
            f"{fmt(metrics.get('target_change_detection_accuracy'))} | "
            f"{fmt(metrics.get('constant_temporal_preservation_accuracy'))} | "
            f"{fmt(metrics.get('temporal_locality_score'))} |"
        )

    lines.append("")

    lines.append("## Latent onset alignment by intervention type\n")
    lines.append("| Intervention type | Exact onset | Within 1 | Miss rate | Late rate | Mean gold-onset shift | Mean peak shift |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    for intervention_type in ["issue_type_change", "state_change", "event_removal", "temporal_reorder"]:
        metrics = latent_by_type.get(intervention_type, {})
        lines.append(
            f"| {intervention_type} | "
            f"{fmt(metrics.get('exact_alignment_accuracy'))} | "
            f"{fmt(metrics.get('within_1_accuracy'))} | "
            f"{fmt(metrics.get('miss_rate'))} | "
            f"{fmt(metrics.get('late_rate'))} | "
            f"{fmt(metrics.get('mean_gold_onset_shift'))} | "
            f"{fmt(metrics.get('mean_peak_shift'))} |"
        )

    lines.append("")

    lines.append("## Latent cosine shift by intervention type\n")
    lines.append("| Intervention type | Count | Mean cosine distance | Std | Min | Max |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for intervention_type in ["issue_type_change", "state_change", "event_removal", "temporal_reorder"]:
        metrics = shift_by_type.get(intervention_type, {})
        lines.append(
            f"| {intervention_type} | "
            f"{metrics.get('count', '—')} | "
            f"{fmt(metrics.get('mean'))} | "
            f"{fmt(metrics.get('std'))} | "
            f"{fmt(metrics.get('min'))} | "
            f"{fmt(metrics.get('max'))} |"
        )

    lines.append("")

    lines.append("## Main interpretation\n")
    lines.append(
        "The results support the central hypothesis in a nuanced way. "
        "Silver structured temporal prefixes preserve intervention locality strongly, "
        "with high constant preservation and strong temporal locality despite extraction noise. "
        "Latent embeddings, in contrast, show uneven intervention sensitivity: they respond very strongly "
        "to issue-type changes but often miss or delay state-change and event-removal interventions."
    )
    lines.append("")
    lines.append(
        "This suggests that dense embeddings encode surface semantic shifts well, but do not cleanly align "
        "with causal state variables under controlled sequential interventions."
    )
    lines.append("")

    lines.append("## Important caution\n")
    lines.append(
        "The silver and latent metrics are not identical. Silver is evaluated through explicit variable "
        "accuracy and locality. Latent embeddings are evaluated through cosine shift and onset alignment. "
        "So the comparison should be framed as complementary evidence, not a direct one-to-one metric match."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    report = build_consolidated_report()
    markdown = build_markdown(report)

    write_json(OUTPUT_JSON, report)
    write_text(OUTPUT_MD, markdown)

    print("\n=== CONSOLIDATED STRUCTURED VS LATENT REPORT ===")
    print(f"JSON written to: {OUTPUT_JSON}")
    print(f"Markdown written to: {OUTPUT_MD}")

    headline = report["headline_comparison"]

    print("\n=== HEADLINE RESULTS ===")
    print(f"Silver temporal locality score: {fmt(headline['silver_temporal_locality_score'])}")
    print(f"Silver constant preservation accuracy: {fmt(headline['silver_constant_preservation_accuracy'])}")
    print(f"Silver target change detection accuracy: {fmt(headline['silver_target_change_detection_accuracy'])}")
    print(f"Latent exact onset alignment: {fmt(headline['latent_exact_onset_alignment'])}")
    print(f"Latent within-1 onset alignment: {fmt(headline['latent_within_1_onset_alignment'])}")
    print(f"Latent miss rate: {fmt(headline['latent_miss_rate'])}")
    print(f"Latent issue_type_change exact onset: {fmt(headline['latent_issue_type_change_exact_onset'])}")
    print(f"Latent state_change exact onset: {fmt(headline['latent_state_change_exact_onset'])}")
    print(f"Latent event_removal exact onset: {fmt(headline['latent_event_removal_exact_onset'])}")
    print(f"Latent temporal_reorder exact onset: {fmt(headline['latent_temporal_reorder_exact_onset'])}")

    print("\n✅ Consolidated report built successfully.")


if __name__ == "__main__":
    main()