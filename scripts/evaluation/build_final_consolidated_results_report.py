#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any, Dict, Optional


CONSOLIDATED_THRESHOLD_PATH = Path(
    "outputs/evaluation/consolidated_structured_vs_latent_report_with_threshold.json"
)
PROBE_REPORT_PATH = Path("outputs/evaluation/latent_state_probe_report.json")

OUTPUT_JSON = Path("outputs/evaluation/final_consolidated_results_report.json")
OUTPUT_MD = Path("outputs/evaluation/final_consolidated_results_report.md")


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

    if isinstance(value, int):
        return str(value)

    return f"{value:.4f}"


def get_probe_metric(probe_report: Dict[str, Any], field: str, metric: str) -> Optional[float]:
    return (
        probe_report
        .get("field_results", {})
        .get(field, {})
        .get(metric)
    )


def get_nested(obj: Dict[str, Any], *keys, default=None):
    cur = obj

    for key in keys:
        if not isinstance(cur, dict):
            return default

        if key not in cur:
            return default

        cur = cur[key]

    return cur


def build_final_report() -> Dict[str, Any]:
    consolidated = read_json(CONSOLIDATED_THRESHOLD_PATH)
    probe = read_json(PROBE_REPORT_PATH)

    consolidated["latent_probe_results"] = probe

    consolidated["headline_comparison"]["probe_issue_type_accuracy"] = get_probe_metric(
        probe, "issue_type", "test_accuracy"
    )
    consolidated["headline_comparison"]["probe_issue_state_accuracy"] = get_probe_metric(
        probe, "issue_state", "test_accuracy"
    )
    consolidated["headline_comparison"]["probe_resolution_delay_accuracy"] = get_probe_metric(
        probe, "resolution_delay", "test_accuracy"
    )
    consolidated["headline_comparison"]["probe_assigned_department_accuracy"] = get_probe_metric(
        probe, "assigned_department", "test_accuracy"
    )
    consolidated["headline_comparison"]["probe_guest_sentiment_accuracy"] = get_probe_metric(
        probe, "guest_sentiment", "test_accuracy"
    )

    consolidated["interpretation"]["probe_takeaway"] = (
        "Linear probes show that latent embeddings contain substantial decodable information "
        "about several structured variables, including issue_type, issue_state, resolution_delay, "
        "assigned_department, and guest_sentiment. However, this decodability does not imply "
        "clean causal alignment: the same embeddings still show weak onset alignment for "
        "state_change and event_removal interventions."
    )

    consolidated["interpretation"]["final_core_claim"] = (
        "The final result supports a nuanced version of the hypothesis: dense embeddings encode "
        "many relevant state variables, but their geometry does not expose intervention-local, "
        "temporally aligned causal behavior as cleanly as explicit structured temporal states."
    )

    return consolidated


def build_markdown(report: Dict[str, Any]) -> str:
    headline = report["headline_comparison"]
    silver = report["silver_structured_results"]
    latent = report["latent_embedding_results"]
    probe = report["latent_probe_results"]

    threshold = report["latent_threshold_sensitivity"]

    field_results = probe["field_results"]

    lines = []

    lines.append("# Final Consolidated Results Report\n")

    lines.append("## 1. Dataset scale\n")
    lines.append(f"- Prefix rows: **{report['dataset_scale']['prefix_rows']}**")
    lines.append(f"- Interventions: **{report['dataset_scale']['interventions']}**")
    lines.append(f"- Latent shift rows: **{report['dataset_scale']['latent_shift_rows']}**")
    lines.append(f"- Embedding model: **{report['dataset_scale']['embedding_model']}**")
    lines.append(f"- Probe train sequence IDs: **{probe['num_train_sequence_ids']}**")
    lines.append(f"- Probe test sequence IDs: **{probe['num_test_sequence_ids']}**")
    lines.append("")

    lines.append("## 2. Headline comparison\n")
    lines.append("| Component | Metric | Value | Meaning |")
    lines.append("|---|---:|---:|---|")
    lines.append(
        f"| Silver structured | Temporal locality score | {fmt(headline['silver_temporal_locality_score'])} | "
        "Strong intervention locality despite extraction noise |"
    )
    lines.append(
        f"| Silver structured | Constant preservation accuracy | {fmt(headline['silver_constant_preservation_accuracy'])} | "
        "Unchanged variables remain stable |"
    )
    lines.append(
        f"| Silver structured | Target change detection accuracy | {fmt(headline['silver_target_change_detection_accuracy'])} | "
        "Structured intervention effects are usually detected |"
    )
    lines.append(
        f"| Latent embeddings | Exact onset alignment | {fmt(headline['latent_exact_onset_alignment'])} | "
        "Only about half of intervention onsets align exactly |"
    )
    lines.append(
        f"| Latent embeddings | State-change exact onset | {fmt(headline['latent_state_change_exact_onset'])} | "
        "Weak causal-state onset tracking |"
    )
    lines.append(
        f"| Latent embeddings | Event-removal exact onset | {fmt(headline['latent_event_removal_exact_onset'])} | "
        "Weak event-dependency onset tracking |"
    )
    lines.append(
        f"| Latent embeddings | Issue-type exact onset | {fmt(headline['latent_issue_type_change_exact_onset'])} | "
        "Strong surface semantic/topic sensitivity |"
    )
    lines.append(
        f"| Latent probes | Issue-state decoding accuracy | {fmt(headline['probe_issue_state_accuracy'])} | "
        "State information is present in embeddings |"
    )
    lines.append(
        f"| Latent probes | Resolution-delay decoding accuracy | {fmt(headline['probe_resolution_delay_accuracy'])} | "
        "Delay information is present in embeddings |"
    )
    lines.append("")

    lines.append("## 3. Silver structured results\n")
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

    lines.append("## 4. Latent shift and onset results\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Overall mean cosine distance | {fmt(latent['overall_mean_cosine_distance'])} |")
    lines.append(f"| Exact onset alignment | {fmt(latent['exact_onset_alignment'])} |")
    lines.append(f"| Within-1 onset alignment | {fmt(latent['within_1_onset_alignment'])} |")
    lines.append(f"| Miss rate | {fmt(latent['miss_rate'])} |")
    lines.append(f"| Late rate | {fmt(latent['late_rate'])} |")
    lines.append("")

    lines.append("## 5. Latent onset by intervention type\n")
    lines.append("| Intervention type | Exact onset | Within 1 | Miss rate | Mean gold-onset shift | Mean peak shift |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for intervention_type in ["issue_type_change", "state_change", "event_removal", "temporal_reorder"]:
        metrics = latent["onset_by_intervention_type"].get(intervention_type, {})
        lines.append(
            f"| {intervention_type} | "
            f"{fmt(metrics.get('exact_alignment_accuracy'))} | "
            f"{fmt(metrics.get('within_1_accuracy'))} | "
            f"{fmt(metrics.get('miss_rate'))} | "
            f"{fmt(metrics.get('mean_gold_onset_shift'))} | "
            f"{fmt(metrics.get('mean_peak_shift'))} |"
        )

    lines.append("")

    lines.append("## 6. Latent probe decoding results\n")
    lines.append("| Field | Type | Accuracy | Balanced accuracy | Macro F1 | Majority baseline | Unseen test label rate | Interpretation |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")

    for field in [
        "room",
        "issue_type",
        "issue_state",
        "resolution_delay",
        "assigned_department",
        "root_cause",
        "guest_sentiment",
    ]:
        result = field_results.get(field, {})

        if not result.get("trained"):
            lines.append(
                f"| {field} | — | — | — | — | — | — | Not trained |"
            )
            continue

        interpretation = ""

        if field == "room":
            interpretation = "Not very meaningful because many room labels are unseen in test"
        elif field == "root_cause":
            interpretation = "Open-ended label; exact classification is difficult"
        elif field in {"issue_type", "assigned_department", "guest_sentiment"}:
            interpretation = "Strongly decodable semantic/static information"
        elif field in {"issue_state", "resolution_delay"}:
            interpretation = "Dynamic state is decodable, but not necessarily causally aligned"
        else:
            interpretation = "Decodability result"

        lines.append(
            f"| {field} | "
            f"{result.get('field_type', '—')} | "
            f"{fmt(result.get('test_accuracy'))} | "
            f"{fmt(result.get('test_balanced_accuracy'))} | "
            f"{fmt(result.get('test_macro_f1'))} | "
            f"{fmt(result.get('majority_baseline_accuracy'))} | "
            f"{fmt(result.get('unseen_test_label_rate'))} | "
            f"{interpretation} |"
        )

    lines.append("")

    lines.append("## 7. Threshold sensitivity summary\n")
    lines.append("| Threshold | Exact | Within 1 | Miss rate |")
    lines.append("|---|---:|---:|---:|")

    for item in threshold["results"]:
        overall = item["overall"]
        lines.append(
            f"| {item['threshold_name']} | "
            f"{fmt(overall.get('exact_alignment_accuracy'))} | "
            f"{fmt(overall.get('within_1_accuracy'))} | "
            f"{fmt(overall.get('miss_rate'))} |"
        )

    lines.append("")

    lines.append("## 8. Final interpretation\n")
    lines.append(
        "The results support the central hypothesis in a nuanced way. "
        "Silver structured temporal representations preserve intervention locality strongly, "
        "with high constant preservation and strong target change detection despite extraction noise."
    )
    lines.append("")
    lines.append(
        "Latent embeddings show a different behavior. They respond very strongly to issue-type changes, "
        "which are large surface semantic/topic changes. However, they show weak exact onset alignment "
        "for state-change and event-removal interventions, suggesting that their geometry does not cleanly "
        "track causal state transitions or event dependencies at the correct timestep."
    )
    lines.append("")
    lines.append(
        "The probe results add an important nuance: embeddings do contain substantial decodable information "
        "about several structured variables, including issue_state and resolution_delay. Therefore, the claim "
        "is not that latent embeddings lack state information. The stronger claim is that decodable information "
        "does not imply intervention-local or temporally aligned causal behavior."
    )
    lines.append("")
    lines.append(
        "**Final core claim:** dense embeddings encode many relevant state variables, but their geometry does not "
        "expose intervention-local, temporally aligned causal behavior as cleanly as explicit structured temporal states."
    )
    lines.append("")

    lines.append("## 9. Paper-safe wording\n")
    lines.append(
        "Do not claim that embeddings are useless or incapable of encoding causal variables. "
        "The correct claim is that embeddings encode many variables but do not reliably organize their changes "
        "around intervention-local causal dynamics."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    report = build_final_report()
    markdown = build_markdown(report)

    write_json(OUTPUT_JSON, report)
    write_text(OUTPUT_MD, markdown)

    headline = report["headline_comparison"]

    print("\n=== FINAL CONSOLIDATED RESULTS REPORT ===")
    print(f"JSON written to: {OUTPUT_JSON}")
    print(f"Markdown written to: {OUTPUT_MD}")

    print("\n=== HEADLINE RESULTS ===")
    print(f"Silver temporal locality score: {fmt(headline['silver_temporal_locality_score'])}")
    print(f"Silver constant preservation accuracy: {fmt(headline['silver_constant_preservation_accuracy'])}")
    print(f"Silver target change detection accuracy: {fmt(headline['silver_target_change_detection_accuracy'])}")
    print(f"Latent exact onset alignment: {fmt(headline['latent_exact_onset_alignment'])}")
    print(f"Latent issue_type_change exact onset: {fmt(headline['latent_issue_type_change_exact_onset'])}")
    print(f"Latent state_change exact onset: {fmt(headline['latent_state_change_exact_onset'])}")
    print(f"Latent event_removal exact onset: {fmt(headline['latent_event_removal_exact_onset'])}")

    print("\n=== PROBE RESULTS ===")
    print(f"Probe issue_type accuracy: {fmt(headline['probe_issue_type_accuracy'])}")
    print(f"Probe issue_state accuracy: {fmt(headline['probe_issue_state_accuracy'])}")
    print(f"Probe resolution_delay accuracy: {fmt(headline['probe_resolution_delay_accuracy'])}")
    print(f"Probe assigned_department accuracy: {fmt(headline['probe_assigned_department_accuracy'])}")
    print(f"Probe guest_sentiment accuracy: {fmt(headline['probe_guest_sentiment_accuracy'])}")

    print("\n✅ Final consolidated report built successfully.")


if __name__ == "__main__":
    main()