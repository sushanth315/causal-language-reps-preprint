#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any, Dict, Optional


CONSOLIDATED_PATH = Path("outputs/evaluation/consolidated_structured_vs_latent_report.json")
THRESHOLD_PATH = Path("outputs/evaluation/latent_onset_threshold_sensitivity_report.json")

OUTPUT_JSON = Path("outputs/evaluation/consolidated_structured_vs_latent_report_with_threshold.json")
OUTPUT_MD = Path("outputs/evaluation/consolidated_structured_vs_latent_report_with_threshold.md")


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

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


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "—"

    return f"{value:.4f}"


def get_type_metric(
    threshold_item: Dict[str, Any],
    intervention_type: str,
    metric: str,
) -> Optional[float]:
    return (
        threshold_item
        .get("by_intervention_type", {})
        .get(intervention_type, {})
        .get(metric)
    )


def build_markdown(report: Dict[str, Any]) -> str:
    headline = report["headline_comparison"]
    silver = report["silver_structured_results"]
    latent = report["latent_embedding_results"]
    threshold = report["latent_threshold_sensitivity"]

    lines = []

    lines.append("# Consolidated Structured vs Latent Report with Threshold Sensitivity\n")

    lines.append("## Headline results\n")
    lines.append("| Measurement | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Silver temporal locality score | {fmt(headline['silver_temporal_locality_score'])} |")
    lines.append(f"| Silver constant preservation accuracy | {fmt(headline['silver_constant_preservation_accuracy'])} |")
    lines.append(f"| Silver target change detection accuracy | {fmt(headline['silver_target_change_detection_accuracy'])} |")
    lines.append(f"| Latent exact onset alignment | {fmt(headline['latent_exact_onset_alignment'])} |")
    lines.append(f"| Latent within-1 onset alignment | {fmt(headline['latent_within_1_onset_alignment'])} |")
    lines.append(f"| Latent miss rate | {fmt(headline['latent_miss_rate'])} |")
    lines.append(f"| Latent issue_type_change exact onset | {fmt(headline['latent_issue_type_change_exact_onset'])} |")
    lines.append(f"| Latent state_change exact onset | {fmt(headline['latent_state_change_exact_onset'])} |")
    lines.append(f"| Latent event_removal exact onset | {fmt(headline['latent_event_removal_exact_onset'])} |")
    lines.append(f"| Latent temporal_reorder exact onset | {fmt(headline['latent_temporal_reorder_exact_onset'])} |")
    lines.append("")

    lines.append("## Structured silver summary\n")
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

    lines.append("## Latent onset alignment summary\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Overall mean cosine distance | {fmt(latent['overall_mean_cosine_distance'])} |")
    lines.append(f"| Exact onset alignment | {fmt(latent['exact_onset_alignment'])} |")
    lines.append(f"| Within-1 onset alignment | {fmt(latent['within_1_onset_alignment'])} |")
    lines.append(f"| Miss rate | {fmt(latent['miss_rate'])} |")
    lines.append(f"| Late rate | {fmt(latent['late_rate'])} |")
    lines.append("")

    lines.append("## Threshold sensitivity: overall\n")
    lines.append("| Threshold | Value | Exact | Within 1 | Miss rate | Late rate |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for item in threshold["results"]:
        overall = item["overall"]
        lines.append(
            f"| {item['threshold_name']} | "
            f"{item['threshold_value']:.6f} | "
            f"{fmt(overall.get('exact_alignment_accuracy'))} | "
            f"{fmt(overall.get('within_1_accuracy'))} | "
            f"{fmt(overall.get('miss_rate'))} | "
            f"{fmt(overall.get('late_rate'))} |"
        )

    lines.append("")

    lines.append("## Threshold sensitivity: exact onset by intervention type\n")
    lines.append("| Threshold | issue_type_change | state_change | event_removal | temporal_reorder |")
    lines.append("|---|---:|---:|---:|---:|")

    for item in threshold["results"]:
        lines.append(
            f"| {item['threshold_name']} | "
            f"{fmt(get_type_metric(item, 'issue_type_change', 'exact_alignment_accuracy'))} | "
            f"{fmt(get_type_metric(item, 'state_change', 'exact_alignment_accuracy'))} | "
            f"{fmt(get_type_metric(item, 'event_removal', 'exact_alignment_accuracy'))} | "
            f"{fmt(get_type_metric(item, 'temporal_reorder', 'exact_alignment_accuracy'))} |"
        )

    lines.append("")

    lines.append("## Main interpretation\n")
    lines.append(
        "The structured silver branch shows strong temporal locality and constant preservation, "
        "despite extraction noise. The latent branch shows a different pattern: embeddings strongly "
        "track issue-type changes, but state-change and event-removal interventions are much weaker."
    )
    lines.append("")
    lines.append(
        "The threshold sensitivity check shows that absolute onset scores vary with the threshold, "
        "but the qualitative pattern remains stable: issue_type_change remains strong across thresholds, "
        "while state_change and event_removal remain much weaker and degrade sharply as the threshold becomes stricter."
    )
    lines.append("")
    lines.append(
        "This supports the central hypothesis in a careful way: dense embeddings encode semantic shifts well, "
        "but do not cleanly align with causal/temporal state variables under controlled sequential interventions."
    )
    lines.append("")

    lines.append("## Important caution\n")
    lines.append(
        "The structured and latent metrics are complementary, not identical. Silver structure is evaluated through "
        "explicit variable accuracy and locality. Latent embeddings are evaluated through cosine shift and onset alignment."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    consolidated = read_json(CONSOLIDATED_PATH)
    threshold = read_json(THRESHOLD_PATH)

    consolidated["latent_threshold_sensitivity"] = threshold
    consolidated["interpretation"]["threshold_sensitivity_takeaway"] = (
        "Absolute latent onset scores vary with threshold, but the qualitative pattern is stable: "
        "issue_type_change is consistently detected strongly, while state_change and event_removal remain weaker."
    )

    markdown = build_markdown(consolidated)

    write_json(OUTPUT_JSON, consolidated)
    write_text(OUTPUT_MD, markdown)

    print("\n=== CONSOLIDATED REPORT WITH THRESHOLD SENSITIVITY ===")
    print(f"JSON written to: {OUTPUT_JSON}")
    print(f"Markdown written to: {OUTPUT_MD}")

    headline = consolidated["headline_comparison"]

    print("\n=== HEADLINE RESULTS ===")
    print(f"Silver temporal locality score: {fmt(headline['silver_temporal_locality_score'])}")
    print(f"Silver constant preservation accuracy: {fmt(headline['silver_constant_preservation_accuracy'])}")
    print(f"Silver target change detection accuracy: {fmt(headline['silver_target_change_detection_accuracy'])}")
    print(f"Latent exact onset alignment: {fmt(headline['latent_exact_onset_alignment'])}")
    print(f"Latent issue_type_change exact onset: {fmt(headline['latent_issue_type_change_exact_onset'])}")
    print(f"Latent state_change exact onset: {fmt(headline['latent_state_change_exact_onset'])}")
    print(f"Latent event_removal exact onset: {fmt(headline['latent_event_removal_exact_onset'])}")

    print("\n=== THRESHOLD SENSITIVITY SUMMARY ===")
    for item in threshold["results"]:
        overall = item["overall"]
        print(
            f"{item['threshold_name']}: "
            f"exact={fmt(overall.get('exact_alignment_accuracy'))}, "
            f"within_1={fmt(overall.get('within_1_accuracy'))}, "
            f"miss={fmt(overall.get('miss_rate'))}"
        )

    print("\n✅ Consolidated threshold-aware report built successfully.")


if __name__ == "__main__":
    main()