#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple


STATE_FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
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


def cosine_distance(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Embedding dim mismatch: {len(a)} vs {len(b)}")

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0

    cosine = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))

    return 1.0 - cosine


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


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "None"

    return f"{value:.6f}"


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    raise KeyError(f"Could not find temporal_state. Keys: {sorted(row.keys())}")


def build_index(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}

    for row in rows:
        key = (
            str(row["intervention_id"]),
            str(row["variant"]),
            int(row["t"]),
        )

        if key in index:
            raise ValueError(f"Duplicate key: {key}")

        index[key] = row

    return index


def build_shift_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    index = build_index(rows)

    intervention_ids = sorted({key[0] for key in index.keys()})

    shift_rows = []
    missing_pairs = 0
    dim_mismatches = 0

    for intervention_id in intervention_ids:
        original_ts = sorted([
            key[2]
            for key in index.keys()
            if key[0] == intervention_id and key[1] == "original"
        ])

        for t in original_ts:
            original_key = (intervention_id, "original", t)
            intervened_key = (intervention_id, "intervened", t)

            if original_key not in index or intervened_key not in index:
                missing_pairs += 1
                continue

            original = index[original_key]
            intervened = index[intervened_key]

            original_embedding = original.get("embedding")
            intervened_embedding = intervened.get("embedding")

            if not isinstance(original_embedding, list) or not isinstance(intervened_embedding, list):
                continue

            if len(original_embedding) != len(intervened_embedding):
                dim_mismatches += 1
                continue

            original_state = get_state(original)
            intervened_state = get_state(intervened)

            changed_fields = []
            unchanged_fields = []

            for field in STATE_FIELDS:
                if original_state.get(field) != intervened_state.get(field):
                    changed_fields.append(field)
                else:
                    unchanged_fields.append(field)

            d = cosine_distance(original_embedding, intervened_embedding)

            shift_rows.append({
                "sequence_id": original.get("sequence_id"),
                "intervention_id": intervention_id,
                "intervention_type": original.get("intervention_type"),
                "t": int(t),
                "embedding_model": original.get("embedding_model"),
                "cosine_distance": d,
                "changed_fields_at_t": changed_fields,
                "unchanged_fields_at_t": unchanged_fields,
                "num_gold_changed_fields_at_t": len(changed_fields),
            })

    print(f"Missing pairs: {missing_pairs}")
    print(f"Dim mismatches: {dim_mismatches}")

    return shift_rows


def summarize_shifts(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_type = defaultdict(list)
    by_t = defaultdict(list)
    by_changed_count = defaultdict(list)

    for row in rows:
        by_type[row["intervention_type"]].append(row)
        by_t[str(row["t"])].append(row)
        by_changed_count[str(row["num_gold_changed_fields_at_t"])].append(row)

    def summarize(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        values = [row["cosine_distance"] for row in group]

        return {
            "count": len(group),
            "mean": safe_mean(values),
            "std": safe_std(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }

    return {
        "overall": summarize(rows),
        "by_intervention_type": {
            key: summarize(value)
            for key, value in sorted(by_type.items())
        },
        "by_timestep": {
            key: summarize(value)
            for key, value in sorted(by_t.items(), key=lambda x: int(x[0]))
        },
        "by_num_gold_changed_fields": {
            key: summarize(value)
            for key, value in sorted(by_changed_count.items(), key=lambda x: int(x[0]))
        },
    }


def compute_threshold(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    unchanged = [
        row["cosine_distance"]
        for row in rows
        if row["num_gold_changed_fields_at_t"] == 0
    ]

    if not unchanged:
        raise ValueError("No unchanged rows found for threshold estimation.")

    noise_mean = mean(unchanged)
    noise_std = pstdev(unchanged) if len(unchanged) > 1 else 0.0
    p95 = percentile(unchanged, 95)
    p99 = percentile(unchanged, 99)

    return {
        "unchanged_count": len(unchanged),
        "noise_mean": noise_mean,
        "noise_std": noise_std,
        "noise_p95": p95,
        "noise_p99": p99,
        "chosen_threshold": max(p95, noise_mean + 3 * noise_std),
        "rule": "max(p95, mean + 3*std) over no-gold-change rows",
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


def evaluate_onset(rows: List[Dict[str, Any]], threshold: float) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["intervention_id"]].append(row)

    onset_rows = []

    for intervention_id, group in sorted(grouped.items()):
        group = sorted(group, key=lambda r: int(r["t"]))

        gold_rows = [
            row for row in group
            if row["num_gold_changed_fields_at_t"] > 0
        ]

        gold_onset_t = gold_rows[0]["t"] if gold_rows else None

        crossing_rows = [
            row for row in group
            if row["cosine_distance"] >= threshold
        ]

        model_onset_t = crossing_rows[0]["t"] if crossing_rows else None

        alignment = classify_alignment(gold_onset_t, model_onset_t)

        onset_error = None
        exact = False
        within_1 = False
        within_2 = False

        if gold_onset_t is not None and model_onset_t is not None:
            onset_error = model_onset_t - gold_onset_t
            exact = onset_error == 0
            within_1 = abs(onset_error) <= 1
            within_2 = abs(onset_error) <= 2

        gold_onset_shift = None

        if gold_onset_t is not None:
            for row in group:
                if row["t"] == gold_onset_t:
                    gold_onset_shift = row["cosine_distance"]
                    break

        peak_row = max(group, key=lambda r: r["cosine_distance"])

        onset_rows.append({
            "sequence_id": group[0].get("sequence_id"),
            "intervention_id": intervention_id,
            "intervention_type": group[0].get("intervention_type"),
            "gold_onset_t": gold_onset_t,
            "model_onset_t": model_onset_t,
            "alignment": alignment,
            "exact_match": exact,
            "within_1": within_1,
            "within_2": within_2,
            "onset_error_signed": onset_error,
            "onset_error_abs": abs(onset_error) if onset_error is not None else None,
            "gold_onset_shift": gold_onset_shift,
            "peak_t": peak_row["t"],
            "peak_shift": peak_row["cosine_distance"],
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

    return {
        "threshold": threshold,
        "overall": summarize(evaluable),
        "by_intervention_type": {
            key: summarize(value)
            for key, value in sorted(by_type.items())
        },
    }, onset_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True, help="Path to embedding JSONL file")
    parser.add_argument("--name", required=True, help="Short model name for output files")
    args = parser.parse_args()

    input_path = Path(args.embeddings)
    name = args.name

    output_shift_rows = Path(f"outputs/evaluation/{name}_temporal_shifts.jsonl")
    output_report = Path(f"outputs/evaluation/{name}_temporal_shift_and_onset_report.json")
    output_onset_rows = Path(f"outputs/evaluation/{name}_onset_rows.jsonl")

    print("\n=== EMBEDDING MODEL SHIFT + ONSET ANALYSIS ===")
    print(f"Input embeddings: {input_path}")
    print(f"Model name: {name}")

    rows = read_jsonl(input_path)
    print(f"Input rows: {len(rows)}")

    shift_rows = build_shift_rows(rows)
    shift_summary = summarize_shifts(shift_rows)

    threshold_info = compute_threshold(shift_rows)
    onset_report, onset_rows = evaluate_onset(
        rows=shift_rows,
        threshold=threshold_info["chosen_threshold"],
    )

    final_report = {
        "input_embeddings": str(input_path),
        "model_name": name,
        "num_embedding_rows": len(rows),
        "num_shift_rows": len(shift_rows),
        "shift_summary": shift_summary,
        "threshold_info": threshold_info,
        "onset_report": onset_report,
    }

    write_jsonl(output_shift_rows, shift_rows)
    write_jsonl(output_onset_rows, onset_rows)
    write_json(output_report, final_report)

    print("\n=== MEAN COSINE DISTANCE BY INTERVENTION TYPE ===")
    for intervention_type, metrics in shift_summary["by_intervention_type"].items():
        print(
            f"{intervention_type}: "
            f"count={metrics['count']}, "
            f"mean={fmt(metrics['mean'])}, "
            f"std={fmt(metrics['std'])}"
        )

    print("\n=== ONSET ALIGNMENT ===")
    overall = onset_report["overall"]
    print(f"Threshold: {fmt(threshold_info['chosen_threshold'])}")
    print(f"Exact: {fmt(overall['exact_alignment_accuracy'])}")
    print(f"Within 1: {fmt(overall['within_1_accuracy'])}")
    print(f"Miss rate: {fmt(overall['miss_rate'])}")

    print("\n=== ONSET BY INTERVENTION TYPE ===")
    for intervention_type, metrics in onset_report["by_intervention_type"].items():
        print(
            f"{intervention_type}: "
            f"exact={fmt(metrics['exact_alignment_accuracy'])}, "
            f"within_1={fmt(metrics['within_1_accuracy'])}, "
            f"miss={fmt(metrics['miss_rate'])}"
        )

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Shift rows: {output_shift_rows}")
    print(f"Onset rows: {output_onset_rows}")
    print(f"Report: {output_report}")

    print("\n✅ Embedding model shift + onset analysis completed.")


if __name__ == "__main__":
    main()