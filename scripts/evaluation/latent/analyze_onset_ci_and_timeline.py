#!/usr/bin/env python3

import argparse
import csv
import json
import math
import random
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt


RANDOM_SEED = 42
DEFAULT_BOOTSTRAPS = 2000

INTERVENTION_ORDER = [
    "issue_type_change",
    "state_change",
    "event_removal",
    "temporal_reorder",
]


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
                raise ValueError(f"JSON parse error in {path} line {line_num}: {e}")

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


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if isinstance(v, (int, float))]

    if not clean:
        return None

    return sum(clean) / len(clean)


def safe_std(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if isinstance(v, (int, float))]

    if len(clean) <= 1:
        return 0.0

    return pstdev(clean)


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


def ci_from_values(values: List[float], lower: float = 2.5, upper: float = 97.5) -> Dict[str, Optional[float]]:
    if not values:
        return {
            "low": None,
            "high": None,
        }

    return {
        "low": percentile(values, lower),
        "high": percentile(values, upper),
    }


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "None"

    return f"{value:.4f}"


def get_metric_value(row: Dict[str, Any], metric: str) -> float:
    value = row.get(metric)

    if not isinstance(value, (int, float)):
        raise KeyError(f"Missing numeric metric '{metric}' in row. Available keys: {sorted(row.keys())}")

    return float(value)


def get_changed_count(row: Dict[str, Any]) -> int:
    if "num_gold_changed_fields_at_t" in row:
        return int(row["num_gold_changed_fields_at_t"])

    if "num_changed_fields" in row:
        return int(row["num_changed_fields"])

    changed_fields = row.get("changed_fields_at_t")

    if isinstance(changed_fields, list):
        return len(changed_fields)

    raise KeyError(
        "Could not determine number of gold changed fields. "
        f"Available keys: {sorted(row.keys())}"
    )


def compute_threshold(rows: List[Dict[str, Any]], metric: str) -> Dict[str, float]:
    unchanged_values = [
        get_metric_value(row, metric)
        for row in rows
        if get_changed_count(row) == 0
    ]

    if not unchanged_values:
        raise ValueError("No unchanged rows found for threshold estimation.")

    noise_mean = mean(unchanged_values)
    noise_std = pstdev(unchanged_values) if len(unchanged_values) > 1 else 0.0
    p90 = percentile(unchanged_values, 90)
    p95 = percentile(unchanged_values, 95)
    p99 = percentile(unchanged_values, 99)

    threshold = max(p95, noise_mean + 3 * noise_std)

    return {
        "unchanged_count": len(unchanged_values),
        "noise_mean": noise_mean,
        "noise_std": noise_std,
        "noise_p90": p90,
        "noise_p95": p95,
        "noise_p99": p99,
        "threshold": threshold,
        "rule": "max(p95, mean + 3*std) over no-gold-change prefix pairs",
    }


def classify_alignment(gold_onset_t: Optional[int], model_onset_t: Optional[int]) -> str:
    if gold_onset_t is None:
        return "no_gold_change"

    if model_onset_t is None:
        return "missed"

    if model_onset_t == gold_onset_t:
        return "exact"

    if model_onset_t < gold_onset_t:
        return "early"

    return "late"


def build_onset_rows(
    rows: List[Dict[str, Any]],
    metric: str,
    threshold: float,
) -> List[Dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        grouped[str(row["intervention_id"])].append(row)

    onset_rows = []

    for intervention_id, group in sorted(grouped.items()):
        group = sorted(group, key=lambda r: int(r["t"]))

        intervention_type = group[0].get("intervention_type")
        sequence_id = group[0].get("sequence_id")

        gold_change_rows = [
            row for row in group
            if get_changed_count(row) > 0
        ]

        gold_onset_t = gold_change_rows[0]["t"] if gold_change_rows else None

        crossing_rows = [
            row for row in group
            if get_metric_value(row, metric) >= threshold
        ]

        model_onset_t = crossing_rows[0]["t"] if crossing_rows else None

        alignment = classify_alignment(gold_onset_t, model_onset_t)

        onset_error = None
        exact = False
        within_1 = False
        within_2 = False

        if gold_onset_t is not None and model_onset_t is not None:
            onset_error = int(model_onset_t) - int(gold_onset_t)
            exact = onset_error == 0
            within_1 = abs(onset_error) <= 1
            within_2 = abs(onset_error) <= 2

        gold_onset_shift = None

        if gold_onset_t is not None:
            for row in group:
                if int(row["t"]) == int(gold_onset_t):
                    gold_onset_shift = get_metric_value(row, metric)
                    break

        peak_row = max(group, key=lambda r: get_metric_value(r, metric))

        onset_rows.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "gold_onset_t": gold_onset_t,
            "model_onset_t": model_onset_t,
            "alignment": alignment,
            "exact_match": exact,
            "within_1": within_1,
            "within_2": within_2,
            "onset_error_signed": onset_error,
            "onset_error_abs": abs(onset_error) if onset_error is not None else None,
            "gold_onset_shift": gold_onset_shift,
            "peak_t": peak_row.get("t"),
            "peak_shift": get_metric_value(peak_row, metric),
        })

    return onset_rows


def summarize_onset_rows(onset_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    evaluable = [
        row for row in onset_rows
        if row["gold_onset_t"] is not None
    ]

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
                "mean_gold_onset_shift": None,
                "mean_peak_shift": None,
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
            "mean_gold_onset_shift": safe_mean([row["gold_onset_shift"] for row in group]),
            "mean_peak_shift": safe_mean([row["peak_shift"] for row in group]),
        }

    by_type = defaultdict(list)

    for row in evaluable:
        by_type[row["intervention_type"]].append(row)

    return {
        "overall": summarize(evaluable),
        "by_intervention_type": {
            intervention_type: summarize(group)
            for intervention_type, group in sorted(by_type.items())
        },
    }


def bootstrap_group_metrics(
    onset_rows: List[Dict[str, Any]],
    num_bootstraps: int,
    random_seed: int,
) -> Dict[str, Any]:
    rng = random.Random(random_seed)

    evaluable = [
        row for row in onset_rows
        if row["gold_onset_t"] is not None
    ]

    by_type = defaultdict(list)

    for row in evaluable:
        by_type[row["intervention_type"]].append(row)

    def bootstrap_one_group(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not group:
            return {}

        exact_values = []
        within_1_values = []
        within_2_values = []
        miss_values = []
        early_values = []
        late_values = []

        n = len(group)

        for _ in range(num_bootstraps):
            sample = [
                group[rng.randrange(n)]
                for _ in range(n)
            ]

            exact_values.append(safe_mean([1.0 if row["exact_match"] else 0.0 for row in sample]))
            within_1_values.append(safe_mean([1.0 if row["within_1"] else 0.0 for row in sample]))
            within_2_values.append(safe_mean([1.0 if row["within_2"] else 0.0 for row in sample]))
            miss_values.append(safe_mean([1.0 if row["alignment"] == "missed" else 0.0 for row in sample]))
            early_values.append(safe_mean([1.0 if row["alignment"] == "early" else 0.0 for row in sample]))
            late_values.append(safe_mean([1.0 if row["alignment"] == "late" else 0.0 for row in sample]))

        return {
            "count": n,
            "exact_alignment_accuracy_ci95": ci_from_values(exact_values),
            "within_1_accuracy_ci95": ci_from_values(within_1_values),
            "within_2_accuracy_ci95": ci_from_values(within_2_values),
            "miss_rate_ci95": ci_from_values(miss_values),
            "early_rate_ci95": ci_from_values(early_values),
            "late_rate_ci95": ci_from_values(late_values),
        }

    return {
        "num_bootstraps": num_bootstraps,
        "overall": bootstrap_one_group(evaluable),
        "by_intervention_type": {
            intervention_type: bootstrap_one_group(group)
            for intervention_type, group in sorted(by_type.items())
        },
    }


def build_timeline_rows(rows: List[Dict[str, Any]], metric: str) -> List[Dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        key = (row.get("intervention_type"), int(row["t"]))
        grouped[key].append(get_metric_value(row, metric))

    timeline_rows = []

    for (intervention_type, t), values in sorted(grouped.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        n = len(values)
        avg = safe_mean(values)
        std = safe_std(values)
        se = std / math.sqrt(n) if n > 0 else None

        ci95_low = None
        ci95_high = None

        if se is not None and avg is not None:
            ci95_low = avg - 1.96 * se
            ci95_high = avg + 1.96 * se

        timeline_rows.append({
            "intervention_type": intervention_type,
            "t": t,
            "n": n,
            "mean": avg,
            "std": std,
            "se": se,
            "ci95_low": ci95_low,
            "ci95_high": ci95_high,
        })

    return timeline_rows


def plot_timeline(timeline_rows: List[Dict[str, Any]], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    by_type = defaultdict(list)

    for row in timeline_rows:
        by_type[row["intervention_type"]].append(row)

    plt.figure(figsize=(8, 5))

    ordered_types = [
        intervention_type
        for intervention_type in INTERVENTION_ORDER
        if intervention_type in by_type
    ]

    extra_types = [
        intervention_type
        for intervention_type in by_type.keys()
        if intervention_type not in ordered_types
    ]

    ordered_types.extend(sorted(extra_types))

    for intervention_type in ordered_types:
        group = sorted(by_type[intervention_type], key=lambda r: int(r["t"]))

        xs = [row["t"] for row in group]
        ys = [row["mean"] for row in group]
        lows = [row["ci95_low"] for row in group]
        highs = [row["ci95_high"] for row in group]

        plt.plot(xs, ys, marker="o", label=intervention_type)
        plt.fill_between(xs, lows, highs, alpha=0.15)

    plt.xlabel("Timestep")
    plt.ylabel("Mean cosine distance")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shift-rows",
        required=True,
        help="Path to temporal shift rows JSONL file.",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Short name for outputs, e.g. openai_3_small.",
    )
    parser.add_argument(
        "--metric",
        default="cosine_distance",
        help="Metric column to analyze. Default: cosine_distance.",
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=DEFAULT_BOOTSTRAPS,
        help="Number of bootstrap resamples.",
    )

    args = parser.parse_args()

    shift_path = Path(args.shift_rows)
    name = args.name
    metric = args.metric
    num_bootstraps = args.bootstraps

    output_dir = Path("outputs/evaluation")

    output_onset_rows = output_dir / f"{name}_onset_ci_rows.jsonl"
    output_timeline_json = output_dir / f"{name}_timeline_rows.json"
    output_timeline_csv = output_dir / f"{name}_timeline_rows.csv"
    output_report = output_dir / f"{name}_onset_ci_and_timeline_report.json"
    output_plot = output_dir / f"{name}_cosine_shift_timeline.png"

    print("\n=== ONSET CONFIDENCE INTERVALS + TIMELINE ANALYSIS ===")
    print(f"Input shift rows: {shift_path}")
    print(f"Name: {name}")
    print(f"Metric: {metric}")
    print(f"Bootstraps: {num_bootstraps}")

    rows = read_jsonl(shift_path)
    print(f"Rows loaded: {len(rows)}")

    threshold_info = compute_threshold(rows, metric)
    threshold = threshold_info["threshold"]

    onset_rows = build_onset_rows(
        rows=rows,
        metric=metric,
        threshold=threshold,
    )

    point_summary = summarize_onset_rows(onset_rows)

    bootstrap_summary = bootstrap_group_metrics(
        onset_rows=onset_rows,
        num_bootstraps=num_bootstraps,
        random_seed=RANDOM_SEED,
    )

    timeline_rows = build_timeline_rows(rows, metric)

    report = {
        "input_shift_rows": str(shift_path),
        "name": name,
        "metric": metric,
        "threshold_info": threshold_info,
        "point_summary": point_summary,
        "bootstrap_summary": bootstrap_summary,
        "outputs": {
            "onset_rows": str(output_onset_rows),
            "timeline_json": str(output_timeline_json),
            "timeline_csv": str(output_timeline_csv),
            "timeline_plot": str(output_plot),
        },
    }

    write_jsonl(output_onset_rows, onset_rows)
    write_json(output_timeline_json, {"timeline_rows": timeline_rows})
    write_csv(
        output_timeline_csv,
        timeline_rows,
        fieldnames=[
            "intervention_type",
            "t",
            "n",
            "mean",
            "std",
            "se",
            "ci95_low",
            "ci95_high",
        ],
    )
    write_json(output_report, report)
    plot_timeline(
        timeline_rows=timeline_rows,
        output_path=output_plot,
        title=f"Mean cosine shift over time: {name}",
    )

    print("\n=== THRESHOLD ===")
    print(f"Threshold: {fmt(threshold)}")
    print(f"Noise count: {threshold_info['unchanged_count']}")
    print(f"Noise mean: {fmt(threshold_info['noise_mean'])}")
    print(f"Noise std: {fmt(threshold_info['noise_std'])}")
    print(f"Noise p95: {fmt(threshold_info['noise_p95'])}")

    print("\n=== ONSET POINT ESTIMATES WITH 95% BOOTSTRAP CI ===")

    def print_group(label: str, point: Dict[str, Any], ci: Dict[str, Any]) -> None:
        exact = point.get("exact_alignment_accuracy")
        within_1 = point.get("within_1_accuracy")
        miss = point.get("miss_rate")

        exact_ci = ci.get("exact_alignment_accuracy_ci95", {})
        within_1_ci = ci.get("within_1_accuracy_ci95", {})
        miss_ci = ci.get("miss_rate_ci95", {})

        print(f"\n{label}")
        print(f"  count: {point.get('count')}")
        print(
            f"  exact: {fmt(exact)} "
            f"[{fmt(exact_ci.get('low'))}, {fmt(exact_ci.get('high'))}]"
        )
        print(
            f"  within_1: {fmt(within_1)} "
            f"[{fmt(within_1_ci.get('low'))}, {fmt(within_1_ci.get('high'))}]"
        )
        print(
            f"  miss: {fmt(miss)} "
            f"[{fmt(miss_ci.get('low'))}, {fmt(miss_ci.get('high'))}]"
        )

    print_group(
        "overall",
        point_summary["overall"],
        bootstrap_summary["overall"],
    )

    for intervention_type, point in point_summary["by_intervention_type"].items():
        ci = bootstrap_summary["by_intervention_type"].get(intervention_type, {})
        print_group(intervention_type, point, ci)

    print("\n=== TIMELINE MEANS ===")
    for intervention_type in INTERVENTION_ORDER:
        group = [
            row for row in timeline_rows
            if row["intervention_type"] == intervention_type
        ]

        if not group:
            continue

        values = ", ".join(
            f"t{row['t']}={fmt(row['mean'])}"
            for row in sorted(group, key=lambda r: int(r["t"]))
        )

        print(f"{intervention_type}: {values}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Report: {output_report}")
    print(f"Onset rows: {output_onset_rows}")
    print(f"Timeline JSON: {output_timeline_json}")
    print(f"Timeline CSV: {output_timeline_csv}")
    print(f"Timeline plot: {output_plot}")

    print("\n✅ Onset CI + timeline analysis completed.")


if __name__ == "__main__":
    main()