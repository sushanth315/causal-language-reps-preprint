#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any, Dict, Optional


FINAL_REPORT_PATH = Path("outputs/evaluation/final_consolidated_results_report.json")
OOF_PROBED_REPORT_PATH = Path("outputs/evaluation/probed_latent_oof_locality_report.json")

OUTPUT_JSON = Path("outputs/evaluation/final_oof_consolidated_results_report.json")
OUTPUT_MD = Path("outputs/evaluation/final_oof_consolidated_results_report.md")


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


def get_nested(obj: Dict[str, Any], *keys, default=None):
    cur = obj

    for key in keys:
        if not isinstance(cur, dict):
            return default

        if key not in cur:
            return default

        cur = cur[key]

    return cur


def build_report() -> Dict[str, Any]:
    final_report = read_json(FINAL_REPORT_PATH)
    oof_report = read_json(OOF_PROBED_REPORT_PATH)

    final_report["oof_probed_latent_results"] = oof_report

    silver = final_report["silver_structured_results"]
    latent = final_report["latent_embedding_results"]
    oof_state = oof_report["state_accuracy"]
    oof_locality = oof_report["locality"]

    final_report["headline_comparison"]["oof_probed_overall_state_accuracy"] = oof_state.get("overall_accuracy")
    final_report["headline_comparison"]["oof_probed_static_field_accuracy"] = oof_state.get("static_field_accuracy")
    final_report["headline_comparison"]["oof_probed_dynamic_field_accuracy"] = oof_state.get("dynamic_field_accuracy")
    final_report["headline_comparison"]["oof_probed_temporal_locality_score"] = oof_locality.get("temporal_locality_score")
    final_report["headline_comparison"]["oof_probed_target_temporal_accuracy"] = oof_locality.get("target_temporal_accuracy")
    final_report["headline_comparison"]["oof_probed_target_change_detection_accuracy"] = oof_locality.get("target_change_detection_accuracy")
    final_report["headline_comparison"]["oof_probed_constant_temporal_preservation_accuracy"] = oof_locality.get("constant_temporal_preservation_accuracy")

    final_report["interpretation"]["oof_probed_latent_takeaway"] = (
        "Full-dataset out-of-fold probe decoding shows that latent embeddings contain recoverable "
        "structured state information. Once decoded into explicit variables, the probed latent states "
        "preserve intervention locality strongly across all prefix pairs. This does not mean raw latent "
        "geometry is causally aligned; rather, it shows that supervised decoding can expose causal/state "
        "variables that are not cleanly visible through raw cosine shift/onset behavior."
    )

    final_report["interpretation"]["final_refined_claim"] = (
        "Dense embeddings encode many relevant state variables, but raw embedding geometry does not cleanly "
        "expose intervention-local temporal dynamics. Explicit structured states and supervised decoded "
        "states make those causal variables more measurable and local."
    )

    return final_report


def build_markdown(report: Dict[str, Any]) -> str:
    headline = report["headline_comparison"]

    silver = report["silver_structured_results"]
    latent = report["latent_embedding_results"]
    oof = report["oof_probed_latent_results"]

    oof_state = oof["state_accuracy"]
    oof_locality = oof["locality"]

    lines = []

    lines.append("# Final OOF Consolidated Results Report\n")

    lines.append("## 1. Representation comparison\n")
    lines.append("| Representation | Evaluation type | Main result | Interpretation |")
    lines.append("|---|---|---:|---|")
    lines.append("| Gold/oracle structured | Oracle reference | 1.0000 | Upper bound by construction |")
    lines.append(
        f"| Silver structured | Temporal locality | {fmt(silver['temporal_locality_score'])} | "
        "Zero-shot/LLM-extracted structure preserves locality strongly |"
    )
    lines.append(
        f"| Raw latent embeddings | Exact onset alignment | {fmt(latent['exact_onset_alignment'])} | "
        "Raw embedding shifts align exactly only about half the time |"
    )
    lines.append(
        f"| OOF probed latent | Temporal locality | {fmt(oof_locality['temporal_locality_score'])} | "
        "Supervised decoded latent states preserve locality strongly |"
    )
    lines.append("")

    lines.append("## 2. Key headline metrics\n")
    lines.append("| Metric | Silver structured | Raw latent | OOF probed latent |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Temporal locality score | {fmt(silver['temporal_locality_score'])} | — | "
        f"{fmt(oof_locality['temporal_locality_score'])} |"
    )
    lines.append(
        f"| Target temporal accuracy | {fmt(silver['target_temporal_accuracy'])} | — | "
        f"{fmt(oof_locality['target_temporal_accuracy'])} |"
    )
    lines.append(
        f"| Target change detection accuracy | {fmt(silver['target_change_detection_accuracy'])} | — | "
        f"{fmt(oof_locality['target_change_detection_accuracy'])} |"
    )
    lines.append(
        f"| Constant preservation accuracy | {fmt(silver['constant_temporal_preservation_accuracy'])} | — | "
        f"{fmt(oof_locality['constant_temporal_preservation_accuracy'])} |"
    )
    lines.append(
        f"| Exact onset alignment | — | {fmt(latent['exact_onset_alignment'])} | — |"
    )
    lines.append(
        f"| State-change exact onset | — | "
        f"{fmt(get_nested(latent, 'onset_by_intervention_type', 'state_change', 'exact_alignment_accuracy'))} | — |"
    )
    lines.append(
        f"| Event-removal exact onset | — | "
        f"{fmt(get_nested(latent, 'onset_by_intervention_type', 'event_removal', 'exact_alignment_accuracy'))} | — |"
    )
    lines.append("")

    lines.append("## 3. OOF probed latent state accuracy\n")
    lines.append("| Field | Accuracy |")
    lines.append("|---|---:|")

    for field, value in oof_state["field_accuracy"].items():
        lines.append(f"| {field} | {fmt(value)} |")

    lines.append("")
    lines.append(f"- Overall state accuracy: **{fmt(oof_state['overall_accuracy'])}**")
    lines.append(f"- Static field accuracy: **{fmt(oof_state['static_field_accuracy'])}**")
    lines.append(f"- Dynamic field accuracy: **{fmt(oof_state['dynamic_field_accuracy'])}**")
    lines.append("")

    lines.append("## 4. OOF probed latent locality by intervention type\n")
    lines.append("| Intervention type | Target temporal accuracy | Target change detection | Constant preservation | Locality score |")
    lines.append("|---|---:|---:|---:|---:|")

    for intervention_type in ["issue_type_change", "state_change", "event_removal", "temporal_reorder"]:
        metrics = oof_locality["by_intervention_type"].get(intervention_type, {})
        lines.append(
            f"| {intervention_type} | "
            f"{fmt(metrics.get('target_temporal_accuracy'))} | "
            f"{fmt(metrics.get('target_change_detection_accuracy'))} | "
            f"{fmt(metrics.get('constant_temporal_preservation_accuracy'))} | "
            f"{fmt(metrics.get('temporal_locality_score'))} |"
        )

    lines.append("")

    lines.append("## 5. Silver structured locality by intervention type\n")
    lines.append("| Intervention type | Target temporal accuracy | Target change detection | Constant preservation | Locality score |")
    lines.append("|---|---:|---:|---:|---:|")

    silver_by_type = silver["locality_by_intervention_type"]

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

    lines.append("## 6. Raw latent onset alignment by intervention type\n")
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

    lines.append("## 7. Final interpretation\n")
    lines.append(
        "The final results support a refined version of the hypothesis. Raw latent embeddings are highly "
        "sensitive to surface semantic changes, especially issue-type changes, but they do not cleanly "
        "track causal state-change and event-removal onsets through raw cosine shift behavior."
    )
    lines.append("")
    lines.append(
        "However, the out-of-fold probe results show that many structured variables are recoverable from "
        "the embeddings. Once decoded into explicit variables, probed latent states preserve intervention "
        "locality strongly across the full dataset."
    )
    lines.append("")
    lines.append(
        "Therefore, the strongest claim is not that latent embeddings lack causal information. The stronger "
        "and more accurate claim is that causal/state information is present but not directly organized in "
        "raw embedding geometry as clean intervention-local temporal dynamics."
    )
    lines.append("")
    lines.append(
        "**Final core claim:** dense embeddings encode many relevant state variables, but explicit structured "
        "states and supervised decoded states make causal variables more measurable, local, and temporally "
        "interpretable."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    report = build_report()
    markdown = build_markdown(report)

    write_json(OUTPUT_JSON, report)
    write_text(OUTPUT_MD, markdown)

    headline = report["headline_comparison"]

    print("\n=== FINAL OOF CONSOLIDATED RESULTS REPORT ===")
    print(f"JSON written to: {OUTPUT_JSON}")
    print(f"Markdown written to: {OUTPUT_MD}")

    print("\n=== HEADLINE COMPARISON ===")
    print(f"Silver temporal locality: {fmt(headline['silver_temporal_locality_score'])}")
    print(f"Silver target change detection: {fmt(headline['silver_target_change_detection_accuracy'])}")
    print(f"Raw latent exact onset: {fmt(headline['latent_exact_onset_alignment'])}")
    print(f"Raw latent state_change exact onset: {fmt(headline['latent_state_change_exact_onset'])}")
    print(f"Raw latent event_removal exact onset: {fmt(headline['latent_event_removal_exact_onset'])}")
    print(f"OOF probed latent temporal locality: {fmt(headline['oof_probed_temporal_locality_score'])}")
    print(f"OOF probed latent target change detection: {fmt(headline['oof_probed_target_change_detection_accuracy'])}")
    print(f"OOF probed latent constant preservation: {fmt(headline['oof_probed_constant_temporal_preservation_accuracy'])}")

    print("\n✅ Final OOF consolidated report built successfully.")


if __name__ == "__main__":
    main()