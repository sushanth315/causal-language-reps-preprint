#!/usr/bin/env python3

import json
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, pstdev, median
from typing import Any, Dict, List, Optional


SHIFT_PATH = Path("outputs/evaluation/latent_temporal_shifts.jsonl")

OUTPUT_JSON = Path("outputs/evaluation/latent_onset_threshold_sensitivity_report.json")
OUTPUT_ROWS = Path("outputs/evaluation/latent_onset_threshold_sensitivity_rows.jsonl")
OUTPUT_MD = Path("outputs/evaluation/latent_onset_threshold_sensitivity_report.md")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON error in {path} line {line_num}: {e}")

    return rows


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def percentile(values: List[float], p: float) -> float:
    values = sorted(values)

    if not values:
        raise ValueError("Cannot compute percentile of empty list.")

    if len(values) == 1:
        return values[0]

    rank = (p / 100.0) * (len(values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    weight = rank - lower

    return values[lower] * (1 - weight) + values[upper] * weight


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if not clean:
        return None

    return mean(clean)


def safe_median(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if not clean:
        return None

    return median(clean)


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "None"

    return f"{value:.4f}"


def compute_thresholds(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    unchanged = [
        row["cosine_distance"]
        for row in rows
        if row.get("num_gold_changed_fields_at_t") == 0
        and isinstance(row.get("cosine_distance"), (int, float))
    ]

    if not unchanged:
        raise ValueError("No unchanged rows found for threshold sensitivity.")

    noise_mean = mean(unchanged)
    noise_std = pstdev(unchanged) if len(unchanged) > 1 else 0.0

    thresholds = {
        "p90": percentile(unchanged, 90),
        "p95": percentile(unchanged, 95),
        "p99": percentile(unchanged, 99),
        "mean_plus_2std": noise_mean + 2 * noise_std,
        "mean_plus_3std": noise_mean + 3 * noise_std,
        "mean_plus_4std": noise_mean + 4 * noise_std,
        "chosen_original_rule_max_p95_mean3std": max(
            percentile(unchanged, 95),
            noise_mean + 3 * noise_std,
        ),
    }

    return thresholds


def classify_alignment(gold_onset_t: Optional[int], latent_onset_t: Optional[int]) -> str:
    if gold_onset_t is None:
        return "no_gold_change"

    if latent_onset_t is None:
        return "missed"

    if latent_onset_t == gold_onset_t:
        return "exact"

    if latent_onset_t < gold_onset_t:
        return "early"

    return "late"


def evaluate_for_threshold(
    rows: List[Dict[str, Any]],
    threshold_name: str,
    threshold_value: float,
) -> Dict[str, Any]:
    groups = defaultdict(list)

    for row in rows:
        groups[row["intervention_id"]].append(row)

    onset_rows = []

    for intervention_id, group in sorted(groups.items()):
        group = sorted(group, key=lambda r: int(r["t"]))

        sequence_id = group[0].get("sequence_id")
        intervention_type = group[0].get("intervention_type")

        gold_change_rows = [
            row for row in group
            if row.get("num_gold_changed_fields_at_t", 0) > 0
        ]

        gold_onset_t = gold_change_rows[0]["t"] if gold_change_rows else None

        latent_crossing_rows = [
            row for row in group
            if isinstance(row.get("cosine_distance"), (int, float))
            and row["cosine_distance"] >= threshold_value
        ]

        latent_onset_t = latent_crossing_rows[0]["t"] if latent_crossing_rows else None

        alignment = classify_alignment(gold_onset_t, latent_onset_t)

        onset_error = None
        exact = False
        within_1 = False
        within_2 = False

        if gold_onset_t is not None and latent_onset_t is not None:
            onset_error = latent_onset_t - gold_onset_t
            exact = onset_error == 0
            within_1 = abs(onset_error) <= 1
            within_2 = abs(onset_error) <= 2

        gold_onset_shift = None

        if gold_onset_t is not None:
            for row in group:
                if row["t"] == gold_onset_t:
                    gold_onset_shift = row.get("cosine_distance")
                    break

        peak_row = max(
            group,
            key=lambda r: r["cosine_distance"]
            if isinstance(r.get("cosine_distance"), (int, float))
            else float("-inf"),
        )

        onset_rows.append({
            "threshold_name": threshold_name,
            "threshold_value": threshold_value,
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "gold_onset_t": gold_onset_t,
            "latent_onset_t": latent_onset_t,
            "alignment": alignment,
            "exact_match": exact,
            "within_1": within_1,
            "within_2": within_2,
            "onset_error_signed": onset_error,
            "onset_error_abs": abs(onset_error) if onset_error is not None else None,
            "gold_onset_shift": gold_onset_shift,
            "peak_t": peak_row.get("t"),
            "peak_shift": peak_row.get("cosine_distance"),
        })

    evaluable = [
        row for row in onset_rows
        if row["gold_onset_t"] is not None
    ]

    by_type = defaultdict(list)

    for row in evaluable:
        by_type[row["intervention_type"]].append(row)

    def summarize(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not group:
            return {
                "count": 0,
                "alignment_counts": {},
                "exact_alignment_accuracy": None,
                "within_1_accuracy": None,
                "within_2_accuracy": None,
                "miss_rate": None,
                "early_rate": None,
                "late_rate": None,
                "mean_abs_onset_error": None,
                "median_abs_onset_error": None,
            }

        return {
            "count": len(group),
            "alignment_counts": dict(Counter(row["alignment"] for row in group)),
            "exact_alignment_accuracy": safe_mean([1.0 if row["exact_match"] else 0.0 for row in group]),
            "within_1_accuracy": safe_mean([1.0 if row["within_1"] else 0.0 for row in group]),
            "within_2_accuracy": safe_mean([1.0 if row["within_2"] else 0.0 for row in group]),
            "miss_rate": safe_mean([1.0 if row["alignment"] == "missed" else 0.0 for row in group]),
            "early_rate": safe_mean([1.0 if row["alignment"] == "early" else 0.0 for row in group]),
            "late_rate": safe_mean([1.0 if row["alignment"] == "late" else 0.0 for row in group]),
            "mean_abs_onset_error": safe_mean([row["onset_error_abs"] for row in group]),
            "median_abs_onset_error": safe_median([row["onset_error_abs"] for row in group]),
        }

    return {
        "threshold_name": threshold_name,
        "threshold_value": threshold_value,
        "overall": summarize(evaluable),
        "by_intervention_type": {
            intervention_type: summarize(group)
            for intervention_type, group in sorted(by_type.items())
        },
        "rows": onset_rows,
    }


def build_markdown(report: Dict[str, Any]) -> str:
    lines = []

    lines.append("# Latent Onset Threshold Sensitivity Report\n")
    lines.append("This report checks whether latent onset alignment depends heavily on the chosen cosine-distance threshold.\n")

    lines.append("## Thresholds\n")
    lines.append("| Threshold name | Value |")
    lines.append("|---|---:|")
    for name, value in report["thresholds"].items():
        lines.append(f"| {name} | {value:.6f} |")
    lines.append("")

    lines.append("## Overall sensitivity\n")
    lines.append("| Threshold | Exact | Within 1 | Within 2 | Miss rate | Late rate | Early rate | Mean abs error |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    for item in report["results"]:
        overall = item["overall"]
        lines.append(
            f"| {item['threshold_name']} | "
            f"{fmt(overall['exact_alignment_accuracy'])} | "
            f"{fmt(overall['within_1_accuracy'])} | "
            f"{fmt(overall['within_2_accuracy'])} | "
            f"{fmt(overall['miss_rate'])} | "
            f"{fmt(overall['late_rate'])} | "
            f"{fmt(overall['early_rate'])} | "
            f"{fmt(overall['mean_abs_onset_error'])} |"
        )

    lines.append("")
    lines.append("## Exact onset by intervention type\n")
    lines.append("| Threshold | issue_type_change | state_change | event_removal | temporal_reorder |")
    lines.append("|---|---:|---:|---:|---:|")

    for item in report["results"]:
        by_type = item["by_intervention_type"]
        lines.append(
            f"| {item['threshold_name']} | "
            f"{fmt(by_type.get('issue_type_change', {}).get('exact_alignment_accuracy'))} | "
            f"{fmt(by_type.get('state_change', {}).get('exact_alignment_accuracy'))} | "
            f"{fmt(by_type.get('event_removal', {}).get('exact_alignment_accuracy'))} | "
            f"{fmt(by_type.get('temporal_reorder', {}).get('exact_alignment_accuracy'))} |"
        )

    lines.append("")
    lines.append("## Interpretation\n")
    lines.append(
        "If the qualitative pattern remains stable across thresholds, then the latent onset conclusion is robust: "
        "embeddings align strongly with issue-type changes but weakly with state-change and event-removal interventions."
    )

    return "\n".join(lines)


def main() -> None:
    rows = read_jsonl(SHIFT_PATH)
    thresholds = compute_thresholds(rows)

    all_result_summaries = []
    all_onset_rows = []

    for name, value in thresholds.items():
        result = evaluate_for_threshold(
            rows=rows,
            threshold_name=name,
            threshold_value=value,
        )

        all_result_summaries.append({
            "threshold_name": result["threshold_name"],
            "threshold_value": result["threshold_value"],
            "overall": result["overall"],
            "by_intervention_type": result["by_intervention_type"],
        })

        all_onset_rows.extend(result["rows"])

    report = {
        "input_shift_path": str(SHIFT_PATH),
        "thresholds": thresholds,
        "results": all_result_summaries,
    }

    write_json(OUTPUT_JSON, report)
    write_jsonl(OUTPUT_ROWS, all_onset_rows)
    write_text(OUTPUT_MD, build_markdown(report))

    print("\n=== LATENT ONSET THRESHOLD SENSITIVITY ===")
    print(f"Input shifts: {SHIFT_PATH}")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Rows: {OUTPUT_ROWS}")
    print(f"Markdown report: {OUTPUT_MD}")

    print("\n=== OVERALL RESULTS BY THRESHOLD ===")
    for item in all_result_summaries:
        overall = item["overall"]
        print(f"\n{item['threshold_name']} = {item['threshold_value']:.6f}")
        print(f"  exact: {fmt(overall['exact_alignment_accuracy'])}")
        print(f"  within_1: {fmt(overall['within_1_accuracy'])}")
        print(f"  miss_rate: {fmt(overall['miss_rate'])}")
        print(f"  late_rate: {fmt(overall['late_rate'])}")

    print("\n=== EXACT ALIGNMENT BY TYPE ===")
    for item in all_result_summaries:
        by_type = item["by_intervention_type"]
        print(f"\n{item['threshold_name']}")
        for intervention_type in ["issue_type_change", "state_change", "event_removal", "temporal_reorder"]:
            exact = by_type.get(intervention_type, {}).get("exact_alignment_accuracy")
            miss = by_type.get(intervention_type, {}).get("miss_rate")
            print(f"  {intervention_type}: exact={fmt(exact)}, miss={fmt(miss)}")

    print("\n✅ Threshold sensitivity analysis completed.")


if __name__ == "__main__":
    main()