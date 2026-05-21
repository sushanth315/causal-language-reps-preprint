#!/usr/bin/env python3

import json
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, pstdev, median
from typing import Any, Dict, List, Optional


SHIFT_PATH = Path("outputs/evaluation/latent_temporal_shifts.jsonl")

OUTPUT_ROWS_PATH = Path("outputs/evaluation/latent_onset_alignment_rows.jsonl")
REPORT_PATH = Path("outputs/evaluation/latent_onset_alignment_report.json")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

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


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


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


def safe_std(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if len(clean) <= 1:
        return 0.0 if len(clean) == 1 else None

    return pstdev(clean)


def percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None

    values_sorted = sorted(values)

    if len(values_sorted) == 1:
        return values_sorted[0]

    rank = (p / 100.0) * (len(values_sorted) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(values_sorted) - 1)
    weight = rank - lower

    return values_sorted[lower] * (1 - weight) + values_sorted[upper] * weight


def summarize_numeric(values: List[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [v for v in values if v is not None]

    if not clean:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }

    return {
        "count": len(clean),
        "mean": mean(clean),
        "median": median(clean),
        "std": pstdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
    }


def compute_noise_threshold(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Estimate latent noise floor using prefix pairs where gold says no structured
    field changed at that timestep.

    This gives us a reasonable threshold for "latent noticed something changed."
    """

    unchanged_distances = [
        row["cosine_distance"]
        for row in rows
        if row.get("num_gold_changed_fields_at_t") == 0
        and isinstance(row.get("cosine_distance"), (int, float))
    ]

    if not unchanged_distances:
        raise ValueError("No unchanged rows found. Cannot estimate noise threshold.")

    noise_mean = mean(unchanged_distances)
    noise_std = pstdev(unchanged_distances) if len(unchanged_distances) > 1 else 0.0
    noise_p95 = percentile(unchanged_distances, 95)
    noise_p99 = percentile(unchanged_distances, 99)

    threshold_mean_3std = noise_mean + (3.0 * noise_std)

    # Conservative but not absurd:
    # use whichever is larger between p95 and mean+3std.
    threshold = max(noise_p95, threshold_mean_3std)

    return {
        "unchanged_count": len(unchanged_distances),
        "noise_mean": noise_mean,
        "noise_std": noise_std,
        "noise_p95": noise_p95,
        "noise_p99": noise_p99,
        "threshold_mean_plus_3std": threshold_mean_3std,
        "chosen_threshold": threshold,
        "threshold_rule": "max(p95 of unchanged cosine distances, mean + 3*std of unchanged cosine distances)",
    }


def classify_alignment(
    gold_onset_t: Optional[int],
    latent_onset_t: Optional[int],
) -> str:
    if gold_onset_t is None:
        return "no_gold_change"

    if latent_onset_t is None:
        return "missed"

    if latent_onset_t == gold_onset_t:
        return "exact"

    if latent_onset_t < gold_onset_t:
        return "early"

    return "late"


def analyze_onset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    threshold_info = compute_noise_threshold(rows)
    threshold = threshold_info["chosen_threshold"]

    groups = defaultdict(list)

    for row in rows:
        groups[row["intervention_id"]].append(row)

    onset_rows = []

    for intervention_id, group_rows in sorted(groups.items()):
        group_rows = sorted(group_rows, key=lambda r: int(r["t"]))

        sequence_id = group_rows[0].get("sequence_id")
        intervention_type = group_rows[0].get("intervention_type")

        gold_change_rows = [
            row for row in group_rows
            if row.get("num_gold_changed_fields_at_t", 0) > 0
        ]

        gold_onset_t = gold_change_rows[0]["t"] if gold_change_rows else None
        gold_onset_changed_fields = (
            gold_change_rows[0].get("gold_changed_fields_at_t", [])
            if gold_change_rows
            else []
        )

        latent_crossing_rows = [
            row for row in group_rows
            if isinstance(row.get("cosine_distance"), (int, float))
            and row["cosine_distance"] >= threshold
        ]

        latent_onset_t = latent_crossing_rows[0]["t"] if latent_crossing_rows else None

        peak_row = max(
            group_rows,
            key=lambda r: r["cosine_distance"]
            if isinstance(r.get("cosine_distance"), (int, float))
            else float("-inf"),
        )

        peak_t = peak_row["t"]
        peak_cosine_distance = peak_row["cosine_distance"]

        alignment = classify_alignment(gold_onset_t, latent_onset_t)

        onset_error = None
        exact_match = False
        within_1 = False
        within_2 = False

        if gold_onset_t is not None and latent_onset_t is not None:
            onset_error = latent_onset_t - gold_onset_t
            exact_match = onset_error == 0
            within_1 = abs(onset_error) <= 1
            within_2 = abs(onset_error) <= 2

        gold_onset_shift = None
        if gold_onset_t is not None:
            for row in group_rows:
                if row["t"] == gold_onset_t:
                    gold_onset_shift = row["cosine_distance"]
                    break

        pre_gold_onset_max_shift = None
        post_gold_onset_max_shift = None

        if gold_onset_t is not None:
            pre_values = [
                row["cosine_distance"]
                for row in group_rows
                if row["t"] < gold_onset_t
                and isinstance(row.get("cosine_distance"), (int, float))
            ]

            post_values = [
                row["cosine_distance"]
                for row in group_rows
                if row["t"] >= gold_onset_t
                and isinstance(row.get("cosine_distance"), (int, float))
            ]

            pre_gold_onset_max_shift = max(pre_values) if pre_values else None
            post_gold_onset_max_shift = max(post_values) if post_values else None

        onset_rows.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "num_prefix_pairs": len(group_rows),
            "threshold": threshold,
            "gold_onset_t": gold_onset_t,
            "gold_onset_changed_fields": gold_onset_changed_fields,
            "latent_onset_t": latent_onset_t,
            "alignment": alignment,
            "onset_error_signed": onset_error,
            "onset_error_abs": abs(onset_error) if onset_error is not None else None,
            "exact_match": exact_match,
            "within_1": within_1,
            "within_2": within_2,
            "peak_t": peak_t,
            "peak_cosine_distance": peak_cosine_distance,
            "gold_onset_cosine_distance": gold_onset_shift,
            "pre_gold_onset_max_shift": pre_gold_onset_max_shift,
            "post_gold_onset_max_shift": post_gold_onset_max_shift,
            "mean_cosine_distance": safe_mean([row["cosine_distance"] for row in group_rows]),
            "max_cosine_distance": peak_cosine_distance,
        })

    return {
        "threshold_info": threshold_info,
        "onset_rows": onset_rows,
    }


def aggregate_report(onset_rows: List[Dict[str, Any]], threshold_info: Dict[str, Any]) -> Dict[str, Any]:
    evaluable_rows = [
        row for row in onset_rows
        if row["gold_onset_t"] is not None
    ]

    by_intervention_type = defaultdict(list)

    for row in evaluable_rows:
        by_intervention_type[row["intervention_type"]].append(row)

    def summarize_group(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not group:
            return {
                "count": 0,
                "exact_alignment_accuracy": None,
                "within_1_accuracy": None,
                "within_2_accuracy": None,
                "miss_rate": None,
                "early_rate": None,
                "late_rate": None,
                "mean_abs_onset_error": None,
                "median_abs_onset_error": None,
                "mean_gold_onset_shift": None,
                "mean_peak_shift": None,
            }

        exact_values = [1.0 if row["exact_match"] else 0.0 for row in group]
        within_1_values = [1.0 if row["within_1"] else 0.0 for row in group]
        within_2_values = [1.0 if row["within_2"] else 0.0 for row in group]

        miss_values = [1.0 if row["alignment"] == "missed" else 0.0 for row in group]
        early_values = [1.0 if row["alignment"] == "early" else 0.0 for row in group]
        late_values = [1.0 if row["alignment"] == "late" else 0.0 for row in group]

        return {
            "count": len(group),
            "alignment_counts": dict(Counter(row["alignment"] for row in group)),
            "exact_alignment_accuracy": safe_mean(exact_values),
            "within_1_accuracy": safe_mean(within_1_values),
            "within_2_accuracy": safe_mean(within_2_values),
            "miss_rate": safe_mean(miss_values),
            "early_rate": safe_mean(early_values),
            "late_rate": safe_mean(late_values),
            "mean_abs_onset_error": safe_mean([row["onset_error_abs"] for row in group]),
            "median_abs_onset_error": safe_median([row["onset_error_abs"] for row in group]),
            "mean_gold_onset_shift": safe_mean([row["gold_onset_cosine_distance"] for row in group]),
            "mean_peak_shift": safe_mean([row["peak_cosine_distance"] for row in group]),
            "mean_max_shift": safe_mean([row["max_cosine_distance"] for row in group]),
        }

    report = {
        "shift_input_path": str(SHIFT_PATH),
        "output_rows_path": str(OUTPUT_ROWS_PATH),
        "threshold_info": threshold_info,
        "total_interventions": len(onset_rows),
        "evaluable_interventions_with_gold_change": len(evaluable_rows),
        "overall": summarize_group(evaluable_rows),
        "by_intervention_type": {
            intervention_type: summarize_group(group)
            for intervention_type, group in sorted(by_intervention_type.items())
        },
        "alignment_counts_overall": dict(Counter(row["alignment"] for row in evaluable_rows)),
        "gold_onset_t_distribution": dict(Counter(str(row["gold_onset_t"]) for row in evaluable_rows)),
        "latent_onset_t_distribution": dict(Counter(str(row["latent_onset_t"]) for row in evaluable_rows)),
        "gold_onset_shift_summary": summarize_numeric([
            row["gold_onset_cosine_distance"] for row in evaluable_rows
        ]),
        "peak_shift_summary": summarize_numeric([
            row["peak_cosine_distance"] for row in evaluable_rows
        ]),
        "abs_onset_error_summary": summarize_numeric([
            row["onset_error_abs"] for row in evaluable_rows
        ]),
    }

    return report


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "None"

    return f"{value:.4f}"


def main() -> None:
    shift_rows = read_jsonl(SHIFT_PATH)

    result = analyze_onset(shift_rows)
    onset_rows = result["onset_rows"]
    threshold_info = result["threshold_info"]

    report = aggregate_report(onset_rows, threshold_info)

    write_jsonl(OUTPUT_ROWS_PATH, onset_rows)
    write_json(REPORT_PATH, report)

    print("\n=== LATENT ONSET ALIGNMENT ANALYSIS ===")
    print(f"Input shifts: {SHIFT_PATH}")
    print(f"Output rows: {OUTPUT_ROWS_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Total interventions: {report['total_interventions']}")
    print(f"Evaluable interventions with gold change: {report['evaluable_interventions_with_gold_change']}")

    print("\n=== THRESHOLD INFO ===")
    print(f"Unchanged rows used for noise floor: {threshold_info['unchanged_count']}")
    print(f"Noise mean: {threshold_info['noise_mean']:.6f}")
    print(f"Noise std: {threshold_info['noise_std']:.6f}")
    print(f"Noise p95: {threshold_info['noise_p95']:.6f}")
    print(f"Noise p99: {threshold_info['noise_p99']:.6f}")
    print(f"Chosen threshold: {threshold_info['chosen_threshold']:.6f}")
    print(f"Rule: {threshold_info['threshold_rule']}")

    print("\n=== OVERALL ONSET ALIGNMENT ===")
    overall = report["overall"]
    print(f"Count: {overall['count']}")
    print(f"Alignment counts: {overall['alignment_counts']}")
    print(f"Exact alignment accuracy: {fmt(overall['exact_alignment_accuracy'])}")
    print(f"Within 1 timestep accuracy: {fmt(overall['within_1_accuracy'])}")
    print(f"Within 2 timesteps accuracy: {fmt(overall['within_2_accuracy'])}")
    print(f"Miss rate: {fmt(overall['miss_rate'])}")
    print(f"Early rate: {fmt(overall['early_rate'])}")
    print(f"Late rate: {fmt(overall['late_rate'])}")
    print(f"Mean abs onset error: {fmt(overall['mean_abs_onset_error'])}")
    print(f"Median abs onset error: {fmt(overall['median_abs_onset_error'])}")
    print(f"Mean gold-onset shift: {fmt(overall['mean_gold_onset_shift'])}")
    print(f"Mean peak shift: {fmt(overall['mean_peak_shift'])}")

    print("\n=== BY INTERVENTION TYPE ===")
    for intervention_type, metrics in report["by_intervention_type"].items():
        print(f"\n{intervention_type}")
        print(f"  Count: {metrics['count']}")
        print(f"  Alignment counts: {metrics['alignment_counts']}")
        print(f"  Exact alignment accuracy: {fmt(metrics['exact_alignment_accuracy'])}")
        print(f"  Within 1 timestep accuracy: {fmt(metrics['within_1_accuracy'])}")
        print(f"  Miss rate: {fmt(metrics['miss_rate'])}")
        print(f"  Early rate: {fmt(metrics['early_rate'])}")
        print(f"  Late rate: {fmt(metrics['late_rate'])}")
        print(f"  Mean abs onset error: {fmt(metrics['mean_abs_onset_error'])}")
        print(f"  Mean gold-onset shift: {fmt(metrics['mean_gold_onset_shift'])}")
        print(f"  Mean peak shift: {fmt(metrics['mean_peak_shift'])}")

    print("\n✅ Latent onset alignment analysis completed.")


if __name__ == "__main__":
    main()