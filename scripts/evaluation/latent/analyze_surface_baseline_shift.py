#!/usr/bin/env python3

import json
import math
import re
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances


INPUT_PATH = Path("data/processed/gold_temporal_prefixes.jsonl")

OUTPUT_ROWS = Path("outputs/evaluation/surface_baseline_shifts.jsonl")
OUTPUT_REPORT = Path("outputs/evaluation/surface_baseline_shift_report.json")
OUTPUT_ONSET_ROWS = Path("outputs/evaluation/surface_baseline_onset_rows.jsonl")
OUTPUT_ONSET_REPORT = Path("outputs/evaluation/surface_baseline_onset_report.json")

STATE_FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]

SURFACE_METRICS = [
    "tfidf_cosine_distance",
    "token_jaccard_distance",
    "token_edit_distance",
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


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def tokenize(text: str) -> List[str]:
    text = normalize_text(text)
    return re.findall(r"[a-z0-9_]+", text)


def token_jaccard_distance(a: str, b: str) -> float:
    tokens_a = set(tokenize(a))
    tokens_b = set(tokenize(b))

    if not tokens_a and not tokens_b:
        return 0.0

    union = tokens_a | tokens_b

    if not union:
        return 0.0

    intersection = tokens_a & tokens_b

    return 1.0 - (len(intersection) / len(union))


def token_edit_distance(a: str, b: str) -> float:
    """
    Normalized token-level Levenshtein distance.

    This is faster and more relevant here than character-level Levenshtein,
    because prefixes are short event texts and we care about word-level edits.
    """
    seq_a = tokenize(a)
    seq_b = tokenize(b)

    n = len(seq_a)
    m = len(seq_b)

    if n == 0 and m == 0:
        return 0.0

    if n == 0 or m == 0:
        return 1.0

    previous = list(range(m + 1))

    for i in range(1, n + 1):
        current = [i] + [0] * m

        for j in range(1, m + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1

            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )

        previous = current

    raw_distance = previous[m]
    normalizer = max(n, m)

    return raw_distance / normalizer


def extract_prefix_text(row: Dict[str, Any]) -> str:
    """
    Tries common field names used in the project.

    If your prefix file uses a different key, this function will raise an error
    and print the available keys.
    """
    candidate_keys = [
        "prefix_text",
        "text",
        "sequence_text",
        "input_text",
        "prefix",
    ]

    for key in candidate_keys:
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            return value

    # Fallback: construct prefix text from prefix_events if present.
    prefix_events = row.get("prefix_events")

    if isinstance(prefix_events, list):
        texts = []

        for event in prefix_events:
            if isinstance(event, dict) and isinstance(event.get("text"), str):
                texts.append(event["text"])

        if texts:
            return " ".join(texts)

    # Fallback: construct prefix text from events if present.
    events = row.get("events")

    if isinstance(events, list):
        texts = []

        for event in events:
            if isinstance(event, dict) and isinstance(event.get("text"), str):
                texts.append(event["text"])

        if texts:
            return " ".join(texts)

    raise KeyError(
        "Could not find prefix text in row. "
        f"Available keys: {sorted(row.keys())}"
    )


def extract_state(row: Dict[str, Any]) -> Dict[str, Any]:
    candidate_keys = [
        "temporal_state",
        "state",
        "gold_state",
    ]

    for key in candidate_keys:
        value = row.get(key)

        if isinstance(value, dict):
            return value

    raise KeyError(
        "Could not find temporal state in row. "
        f"Available keys: {sorted(row.keys())}"
    )


def build_prefix_index(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}

    for row in rows:
        intervention_id = row.get("intervention_id")
        variant = row.get("variant")
        t = row.get("t")

        if intervention_id is None or variant is None or t is None:
            raise KeyError(
                "Missing intervention_id, variant, or t in row. "
                f"Available keys: {sorted(row.keys())}"
            )

        key = (str(intervention_id), str(variant), int(t))

        if key in index:
            raise ValueError(f"Duplicate prefix key: {key}")

        index[key] = row

    return index


def compute_tfidf_distances(pairs: List[Dict[str, Any]]) -> List[float]:
    texts = []

    for pair in pairs:
        texts.append(pair["original_text"])
        texts.append(pair["intervened_text"])

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        token_pattern=r"(?u)\b\w+\b",
    )

    matrix = vectorizer.fit_transform(texts)

    distances = []

    for i in range(0, matrix.shape[0], 2):
        d = cosine_distances(matrix[i], matrix[i + 1])[0, 0]
        distances.append(float(d))

    return distances


def build_pairs(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    index = build_prefix_index(rows)

    intervention_ids = sorted({
        key[0]
        for key in index.keys()
    })

    pairs = []
    missing_pairs = []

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
                missing_pairs.append({
                    "intervention_id": intervention_id,
                    "t": t,
                    "original_present": original_key in index,
                    "intervened_present": intervened_key in index,
                })
                continue

            original_row = index[original_key]
            intervened_row = index[intervened_key]

            original_state = extract_state(original_row)
            intervened_state = extract_state(intervened_row)

            changed_fields = []
            unchanged_fields = []

            for field in STATE_FIELDS:
                if original_state.get(field) != intervened_state.get(field):
                    changed_fields.append(field)
                else:
                    unchanged_fields.append(field)

            pairs.append({
                "sequence_id": original_row.get("sequence_id"),
                "intervention_id": intervention_id,
                "intervention_type": original_row.get("intervention_type"),
                "t": int(t),
                "original_prefix_id": original_row.get("prefix_id"),
                "intervened_prefix_id": intervened_row.get("prefix_id"),
                "original_text": extract_prefix_text(original_row),
                "intervened_text": extract_prefix_text(intervened_row),
                "changed_fields_at_t": changed_fields,
                "unchanged_fields_at_t": unchanged_fields,
                "num_gold_changed_fields_at_t": len(changed_fields),
            })

    if missing_pairs:
        print(f"WARNING: missing prefix pairs: {len(missing_pairs)}")
        print(f"First missing pairs: {missing_pairs[:5]}")

    return pairs


def summarize_shift_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    report = {
        "count": len(rows),
        "overall": {},
        "by_intervention_type": {},
        "by_timestep": {},
        "by_num_gold_changed_fields": {},
    }

    for metric in SURFACE_METRICS:
        values = [row[metric] for row in rows]
        report["overall"][metric] = {
            "mean": safe_mean(values),
            "std": safe_std(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }

    by_type = defaultdict(list)
    by_t = defaultdict(list)
    by_changed_count = defaultdict(list)

    for row in rows:
        by_type[row["intervention_type"]].append(row)
        by_t[str(row["t"])].append(row)
        by_changed_count[str(row["num_gold_changed_fields_at_t"])].append(row)

    def summarize_group(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = {
            "count": len(group_rows),
        }

        for metric in SURFACE_METRICS:
            values = [row[metric] for row in group_rows]
            out[metric] = {
                "mean": safe_mean(values),
                "std": safe_std(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }

        return out

    report["by_intervention_type"] = {
        key: summarize_group(value)
        for key, value in sorted(by_type.items())
    }

    report["by_timestep"] = {
        key: summarize_group(value)
        for key, value in sorted(by_t.items(), key=lambda x: int(x[0]))
    }

    report["by_num_gold_changed_fields"] = {
        key: summarize_group(value)
        for key, value in sorted(by_changed_count.items(), key=lambda x: int(x[0]))
    }

    return report


def compute_thresholds(rows: List[Dict[str, Any]], metric: str) -> Dict[str, float]:
    unchanged_values = [
        row[metric]
        for row in rows
        if row["num_gold_changed_fields_at_t"] == 0
        and isinstance(row.get(metric), (int, float))
    ]

    if not unchanged_values:
        raise ValueError(f"No unchanged rows found for metric: {metric}")

    noise_mean = mean(unchanged_values)
    noise_std = pstdev(unchanged_values) if len(unchanged_values) > 1 else 0.0

    p90 = percentile(unchanged_values, 90)
    p95 = percentile(unchanged_values, 95)
    p99 = percentile(unchanged_values, 99)

    return {
        "noise_count": len(unchanged_values),
        "noise_mean": noise_mean,
        "noise_std": noise_std,
        "noise_p90": p90,
        "noise_p95": p95,
        "noise_p99": p99,
        "threshold_p95": p95,
        "threshold_mean_plus_3std": noise_mean + 3 * noise_std,
        "chosen_threshold": max(p95, noise_mean + 3 * noise_std),
    }


def classify_alignment(gold_onset_t: Optional[int], surface_onset_t: Optional[int]) -> str:
    if gold_onset_t is None:
        return "no_gold_change"

    if surface_onset_t is None:
        return "missed"

    if surface_onset_t == gold_onset_t:
        return "exact"

    if surface_onset_t < gold_onset_t:
        return "early"

    return "late"


def evaluate_onset_for_metric(
    rows: List[Dict[str, Any]],
    metric: str,
    threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["intervention_id"]].append(row)

    onset_rows = []

    for intervention_id, group in sorted(grouped.items()):
        group = sorted(group, key=lambda r: int(r["t"]))

        sequence_id = group[0].get("sequence_id")
        intervention_type = group[0].get("intervention_type")

        gold_change_rows = [
            row for row in group
            if row["num_gold_changed_fields_at_t"] > 0
        ]

        gold_onset_t = gold_change_rows[0]["t"] if gold_change_rows else None

        surface_crossing_rows = [
            row for row in group
            if isinstance(row.get(metric), (int, float))
            and row[metric] >= threshold
        ]

        surface_onset_t = surface_crossing_rows[0]["t"] if surface_crossing_rows else None

        alignment = classify_alignment(gold_onset_t, surface_onset_t)

        onset_error = None
        exact = False
        within_1 = False
        within_2 = False

        if gold_onset_t is not None and surface_onset_t is not None:
            onset_error = surface_onset_t - gold_onset_t
            exact = onset_error == 0
            within_1 = abs(onset_error) <= 1
            within_2 = abs(onset_error) <= 2

        gold_onset_shift = None

        if gold_onset_t is not None:
            for row in group:
                if row["t"] == gold_onset_t:
                    gold_onset_shift = row.get(metric)
                    break

        peak_row = max(
            group,
            key=lambda r: r[metric]
            if isinstance(r.get(metric), (int, float))
            else float("-inf"),
        )

        onset_rows.append({
            "metric": metric,
            "threshold": threshold,
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "gold_onset_t": gold_onset_t,
            "surface_onset_t": surface_onset_t,
            "alignment": alignment,
            "exact_match": exact,
            "within_1": within_1,
            "within_2": within_2,
            "onset_error_signed": onset_error,
            "onset_error_abs": abs(onset_error) if onset_error is not None else None,
            "gold_onset_shift": gold_onset_shift,
            "peak_t": peak_row.get("t"),
            "peak_shift": peak_row.get(metric),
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

    report = {
        "metric": metric,
        "threshold": threshold,
        "overall": summarize(evaluable),
        "by_intervention_type": {
            intervention_type: summarize(group)
            for intervention_type, group in sorted(by_type.items())
        },
    }

    return report, onset_rows


def main() -> None:
    print("\n=== SURFACE BASELINE SHIFT ANALYSIS ===")
    print(f"Input prefixes: {INPUT_PATH}")

    rows = read_jsonl(INPUT_PATH)
    print(f"Input rows: {len(rows)}")

    pairs = build_pairs(rows)
    print(f"Original/intervened prefix pairs: {len(pairs)}")

    print("\nComputing TF-IDF cosine distances...")
    tfidf_distances = compute_tfidf_distances(pairs)

    shift_rows = []

    for pair, tfidf_distance in zip(pairs, tfidf_distances):
        original_text = pair["original_text"]
        intervened_text = pair["intervened_text"]

        row = {
            "sequence_id": pair["sequence_id"],
            "intervention_id": pair["intervention_id"],
            "intervention_type": pair["intervention_type"],
            "t": pair["t"],
            "original_prefix_id": pair["original_prefix_id"],
            "intervened_prefix_id": pair["intervened_prefix_id"],
            "num_gold_changed_fields_at_t": pair["num_gold_changed_fields_at_t"],
            "changed_fields_at_t": pair["changed_fields_at_t"],
            "unchanged_fields_at_t": pair["unchanged_fields_at_t"],
            "original_text_len_chars": len(original_text),
            "intervened_text_len_chars": len(intervened_text),
            "original_text_len_tokens": len(tokenize(original_text)),
            "intervened_text_len_tokens": len(tokenize(intervened_text)),
            "tfidf_cosine_distance": tfidf_distance,
            "token_jaccard_distance": token_jaccard_distance(original_text, intervened_text),
            "token_edit_distance": token_edit_distance(original_text, intervened_text),
        }

        shift_rows.append(row)

    shift_report = summarize_shift_rows(shift_rows)

    thresholds = {}
    onset_reports = {}
    all_onset_rows = []

    for metric in SURFACE_METRICS:
        threshold_info = compute_thresholds(shift_rows, metric)
        thresholds[metric] = threshold_info

        onset_report, onset_rows = evaluate_onset_for_metric(
            rows=shift_rows,
            metric=metric,
            threshold=threshold_info["chosen_threshold"],
        )

        onset_reports[metric] = onset_report
        all_onset_rows.extend(onset_rows)

    final_shift_report = {
        "input_path": str(INPUT_PATH),
        "num_input_prefix_rows": len(rows),
        "num_prefix_pairs": len(shift_rows),
        "surface_metrics": SURFACE_METRICS,
        "shift_summary": shift_report,
        "thresholds": thresholds,
        "interpretation_hint": {
            "what_this_tests": (
                "This tests whether raw original/intervened prefix differences are already visible "
                "from surface text similarity baselines such as TF-IDF, token overlap, and token edit distance."
            ),
            "how_to_use": (
                "Compare these results to latent embedding cosine shifts and latent onset alignment. "
                "If surface baselines show the same pattern as raw embeddings, then raw embedding behavior may be largely driven by lexical edit magnitude."
            ),
        },
    }

    final_onset_report = {
        "input_shift_rows": str(OUTPUT_ROWS),
        "num_prefix_pairs": len(shift_rows),
        "surface_metrics": SURFACE_METRICS,
        "thresholds": thresholds,
        "onset_reports": onset_reports,
    }

    write_jsonl(OUTPUT_ROWS, shift_rows)
    write_json(OUTPUT_REPORT, final_shift_report)
    write_jsonl(OUTPUT_ONSET_ROWS, all_onset_rows)
    write_json(OUTPUT_ONSET_REPORT, final_onset_report)

    print("\n=== MEAN SURFACE SHIFT BY INTERVENTION TYPE ===")
    for intervention_type, summary in shift_report["by_intervention_type"].items():
        print(f"\n{intervention_type}")
        print(f"  count: {summary['count']}")
        for metric in SURFACE_METRICS:
            print(f"  {metric}: mean={fmt(summary[metric]['mean'])}, std={fmt(summary[metric]['std'])}")

    print("\n=== SURFACE ONSET ALIGNMENT BY METRIC ===")
    for metric, report in onset_reports.items():
        overall = report["overall"]
        print(f"\n{metric}")
        print(f"  threshold: {fmt(report['threshold'])}")
        print(f"  exact: {fmt(overall['exact_alignment_accuracy'])}")
        print(f"  within_1: {fmt(overall['within_1_accuracy'])}")
        print(f"  miss_rate: {fmt(overall['miss_rate'])}")

        print("  by intervention type:")
        for intervention_type, metrics in report["by_intervention_type"].items():
            print(
                f"    {intervention_type}: "
                f"exact={fmt(metrics['exact_alignment_accuracy'])}, "
                f"within_1={fmt(metrics['within_1_accuracy'])}, "
                f"miss={fmt(metrics['miss_rate'])}"
            )

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Shift rows: {OUTPUT_ROWS}")
    print(f"Shift report: {OUTPUT_REPORT}")
    print(f"Onset rows: {OUTPUT_ONSET_ROWS}")
    print(f"Onset report: {OUTPUT_ONSET_REPORT}")

    print("\n✅ Surface baseline shift analysis completed.")


if __name__ == "__main__":
    main()