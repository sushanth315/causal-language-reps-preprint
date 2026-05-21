#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
from typing import Any, Dict, List, Tuple, Optional


GOLD_PATH = Path("data/processed/gold_temporal_dataset.jsonl")
SILVER_PATH = Path("data/processed/silver_temporal_dataset.jsonl")

REPORT_PATH = Path("outputs/evaluation/silver_temporal_vs_gold_report.json")
ROW_METRICS_PATH = Path("outputs/evaluation/silver_temporal_vs_gold_row_metrics.jsonl")
MISMATCHES_PATH = Path("outputs/evaluation/silver_temporal_vs_gold_mismatches.jsonl")

STATE_FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]

DYNAMIC_FIELDS = [
    "issue_state",
    "resolution_delay",
    "root_cause",
    "guest_sentiment",
]

STATIC_FIELDS = [
    "room",
    "issue_type",
    "assigned_department",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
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


def index_by_intervention_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index = {}

    for row in rows:
        intervention_id = row.get("intervention_id")

        if not intervention_id:
            continue

        index[intervention_id] = row

    return index


def get_state(item: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(item, dict):
        return {}

    if "state" in item and isinstance(item["state"], dict):
        return item["state"]

    return item


def get_temporal_states(row: Dict[str, Any], variant: str, source: str) -> List[Dict[str, Any]]:
    if source == "gold":
        if variant == "original":
            return row.get("original_temporal_states", [])
        if variant == "intervened":
            return row.get("intervened_temporal_states", [])

    if source == "silver":
        if variant == "original":
            return row.get("silver_original_temporal_states", [])
        if variant == "intervened":
            return row.get("silver_intervened_temporal_states", [])

    raise ValueError(f"Unknown source={source}, variant={variant}")


def state_accuracy(
    gold_states: List[Dict[str, Any]],
    silver_states: List[Dict[str, Any]],
    *,
    sequence_id: str,
    intervention_id: str,
    intervention_type: str,
    variant: str,
) -> Tuple[Optional[float], Counter, Counter, List[Dict[str, Any]], Dict[str, Any]]:
    total = 0
    correct = 0

    field_totals = Counter()
    field_correct = Counter()

    t_totals = Counter()
    t_correct = Counter()

    mismatches = []

    length_issue = None

    if len(gold_states) != len(silver_states):
        length_issue = {
            "gold_length": len(gold_states),
            "silver_length": len(silver_states),
        }

    n = min(len(gold_states), len(silver_states))

    for idx in range(n):
        t = idx + 1
        gold_state = get_state(gold_states[idx])
        silver_state = get_state(silver_states[idx])

        for field in STATE_FIELDS:
            gold_value = gold_state.get(field)
            silver_value = silver_state.get(field)

            total += 1
            field_totals[field] += 1
            t_totals[t] += 1

            if gold_value == silver_value:
                correct += 1
                field_correct[field] += 1
                t_correct[t] += 1
            else:
                mismatches.append({
                    "sequence_id": sequence_id,
                    "intervention_id": intervention_id,
                    "intervention_type": intervention_type,
                    "variant": variant,
                    "t": t,
                    "field": field,
                    "gold_value": gold_value,
                    "silver_value": silver_value,
                })

    accuracy = correct / total if total else None

    diagnostics = {
        "total_comparisons": total,
        "correct_comparisons": correct,
        "length_issue": length_issue,
    }

    field_accuracy_counts = Counter()

    for field in STATE_FIELDS:
        field_accuracy_counts[(field, "correct")] = field_correct[field]
        field_accuracy_counts[(field, "total")] = field_totals[field]

    t_accuracy_counts = Counter()

    for t in t_totals:
        t_accuracy_counts[(t, "correct")] = t_correct[t]
        t_accuracy_counts[(t, "total")] = t_totals[t]

    return accuracy, field_accuracy_counts, t_accuracy_counts, mismatches, diagnostics


def temporal_locality_metrics(
    gold_original_states: List[Dict[str, Any]],
    gold_intervened_states: List[Dict[str, Any]],
    silver_original_states: List[Dict[str, Any]],
    silver_intervened_states: List[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """
    Temporal locality is computed at each aligned timestep.

    For each timestep and field:
    - If gold original != gold intervened, that field is a target/change pair.
      We check whether silver intervened equals gold intervened.
    - If gold original == gold intervened, that field is a constant pair.
      We check whether silver original == silver intervened.

    This mirrors the earlier full-sequence silver intervention evaluation,
    but expands it across temporal states.
    """

    n = min(
        len(gold_original_states),
        len(gold_intervened_states),
        len(silver_original_states),
        len(silver_intervened_states),
    )

    target_total = 0
    target_correct = 0
    target_change_detect_total = 0
    target_change_detect_correct = 0

    constant_total = 0
    constant_correct = 0

    all_total = 0
    all_correct = 0

    for idx in range(n):
        gold_original = get_state(gold_original_states[idx])
        gold_intervened = get_state(gold_intervened_states[idx])
        silver_original = get_state(silver_original_states[idx])
        silver_intervened = get_state(silver_intervened_states[idx])

        for field in STATE_FIELDS:
            gold_original_value = gold_original.get(field)
            gold_intervened_value = gold_intervened.get(field)
            silver_original_value = silver_original.get(field)
            silver_intervened_value = silver_intervened.get(field)

            all_total += 1

            if gold_original_value != gold_intervened_value:
                target_total += 1
                target_change_detect_total += 1

                if silver_intervened_value == gold_intervened_value:
                    target_correct += 1
                    all_correct += 1

                if silver_original_value != silver_intervened_value:
                    target_change_detect_correct += 1

            else:
                constant_total += 1

                if silver_original_value == silver_intervened_value:
                    constant_correct += 1
                    all_correct += 1

    return {
        "target_temporal_accuracy": target_correct / target_total if target_total else None,
        "target_change_detection_accuracy": (
            target_change_detect_correct / target_change_detect_total
            if target_change_detect_total
            else None
        ),
        "constant_temporal_preservation_accuracy": (
            constant_correct / constant_total
            if constant_total
            else None
        ),
        "temporal_locality_score": all_correct / all_total if all_total else None,
        "target_temporal_total": target_total,
        "constant_temporal_total": constant_total,
        "aligned_timesteps_for_locality": n,
    }


def aggregate_field_counts(counter: Counter) -> Dict[str, float]:
    output = {}

    for field in STATE_FIELDS:
        correct = counter[(field, "correct")]
        total = counter[(field, "total")]
        output[field] = correct / total if total else None

    return output


def aggregate_t_counts(counter: Counter) -> Dict[str, float]:
    all_t = sorted({key[0] for key in counter.keys() if isinstance(key, tuple)})

    output = {}

    for t in all_t:
        correct = counter[(t, "correct")]
        total = counter[(t, "total")]
        output[str(t)] = correct / total if total else None

    return output


def evaluate() -> Dict[str, Any]:
    gold_rows = read_jsonl(GOLD_PATH)
    silver_rows = read_jsonl(SILVER_PATH)

    gold_index = index_by_intervention_id(gold_rows)
    silver_index = index_by_intervention_id(silver_rows)

    row_metrics = []
    all_mismatches = []

    missing_in_silver = []
    missing_in_gold = []

    combined_field_counts = Counter()
    original_field_counts = Counter()
    intervened_field_counts = Counter()

    combined_t_counts = Counter()
    original_t_counts = Counter()
    intervened_t_counts = Counter()

    by_intervention_type = defaultdict(lambda: defaultdict(list))
    by_variant = defaultdict(list)

    length_issues = []

    evaluated = 0

    for intervention_id, gold_row in gold_index.items():
        if intervention_id not in silver_index:
            missing_in_silver.append(intervention_id)
            continue

        silver_row = silver_index[intervention_id]

        sequence_id = gold_row.get("sequence_id")
        intervention_type = gold_row.get("intervention_type")

        gold_original_states = get_temporal_states(gold_row, "original", "gold")
        gold_intervened_states = get_temporal_states(gold_row, "intervened", "gold")
        silver_original_states = get_temporal_states(silver_row, "original", "silver")
        silver_intervened_states = get_temporal_states(silver_row, "intervened", "silver")

        (
            original_accuracy,
            original_field_counter,
            original_t_counter,
            original_mismatches,
            original_diagnostics,
        ) = state_accuracy(
            gold_original_states,
            silver_original_states,
            sequence_id=sequence_id,
            intervention_id=intervention_id,
            intervention_type=intervention_type,
            variant="original",
        )

        (
            intervened_accuracy,
            intervened_field_counter,
            intervened_t_counter,
            intervened_mismatches,
            intervened_diagnostics,
        ) = state_accuracy(
            gold_intervened_states,
            silver_intervened_states,
            sequence_id=sequence_id,
            intervention_id=intervention_id,
            intervention_type=intervention_type,
            variant="intervened",
        )

        combined_accuracy = safe_mean([original_accuracy, intervened_accuracy])

        locality = temporal_locality_metrics(
            gold_original_states,
            gold_intervened_states,
            silver_original_states,
            silver_intervened_states,
        )

        row = {
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "original_temporal_accuracy": original_accuracy,
            "intervened_temporal_accuracy": intervened_accuracy,
            "combined_temporal_accuracy": combined_accuracy,
            "target_temporal_accuracy": locality["target_temporal_accuracy"],
            "target_change_detection_accuracy": locality["target_change_detection_accuracy"],
            "constant_temporal_preservation_accuracy": locality["constant_temporal_preservation_accuracy"],
            "temporal_locality_score": locality["temporal_locality_score"],
            "target_temporal_total": locality["target_temporal_total"],
            "constant_temporal_total": locality["constant_temporal_total"],
            "aligned_timesteps_for_locality": locality["aligned_timesteps_for_locality"],
            "original_gold_temporal_len": len(gold_original_states),
            "original_silver_temporal_len": len(silver_original_states),
            "intervened_gold_temporal_len": len(gold_intervened_states),
            "intervened_silver_temporal_len": len(silver_intervened_states),
            "original_total_comparisons": original_diagnostics["total_comparisons"],
            "intervened_total_comparisons": intervened_diagnostics["total_comparisons"],
        }

        if original_diagnostics["length_issue"]:
            length_issues.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "variant": "original",
                **original_diagnostics["length_issue"],
            })

        if intervened_diagnostics["length_issue"]:
            length_issues.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "variant": "intervened",
                **intervened_diagnostics["length_issue"],
            })

        row_metrics.append(row)

        all_mismatches.extend(original_mismatches)
        all_mismatches.extend(intervened_mismatches)

        original_field_counts.update(original_field_counter)
        intervened_field_counts.update(intervened_field_counter)
        combined_field_counts.update(original_field_counter)
        combined_field_counts.update(intervened_field_counter)

        original_t_counts.update(original_t_counter)
        intervened_t_counts.update(intervened_t_counter)
        combined_t_counts.update(original_t_counter)
        combined_t_counts.update(intervened_t_counter)

        by_variant["original_temporal_accuracy"].append(original_accuracy)
        by_variant["intervened_temporal_accuracy"].append(intervened_accuracy)

        for metric_name in [
            "original_temporal_accuracy",
            "intervened_temporal_accuracy",
            "combined_temporal_accuracy",
            "target_temporal_accuracy",
            "target_change_detection_accuracy",
            "constant_temporal_preservation_accuracy",
            "temporal_locality_score",
        ]:
            by_intervention_type[intervention_type][metric_name].append(row[metric_name])

        evaluated += 1

    for intervention_id in silver_index:
        if intervention_id not in gold_index:
            missing_in_gold.append(intervention_id)

    report_by_intervention_type = {}

    for intervention_type, metrics in by_intervention_type.items():
        report_by_intervention_type[intervention_type] = {
            "count": len(metrics["combined_temporal_accuracy"]),
        }

        for metric_name, values in metrics.items():
            report_by_intervention_type[intervention_type][metric_name] = safe_mean(values)

    mismatch_by_field = Counter(m["field"] for m in all_mismatches)
    mismatch_by_variant = Counter(m["variant"] for m in all_mismatches)
    mismatch_by_intervention_type = Counter(m["intervention_type"] for m in all_mismatches)

    report = {
        "gold_path": str(GOLD_PATH),
        "silver_path": str(SILVER_PATH),
        "gold_rows": len(gold_rows),
        "silver_rows": len(silver_rows),
        "evaluated_rows": evaluated,
        "missing_in_silver": missing_in_silver,
        "missing_in_gold": missing_in_gold,
        "length_issues": length_issues,
        "main_metrics": {
            "original_temporal_accuracy": safe_mean(
                [r["original_temporal_accuracy"] for r in row_metrics]
            ),
            "intervened_temporal_accuracy": safe_mean(
                [r["intervened_temporal_accuracy"] for r in row_metrics]
            ),
            "combined_temporal_accuracy": safe_mean(
                [r["combined_temporal_accuracy"] for r in row_metrics]
            ),
            "target_temporal_accuracy": safe_mean(
                [r["target_temporal_accuracy"] for r in row_metrics]
            ),
            "target_change_detection_accuracy": safe_mean(
                [r["target_change_detection_accuracy"] for r in row_metrics]
            ),
            "constant_temporal_preservation_accuracy": safe_mean(
                [r["constant_temporal_preservation_accuracy"] for r in row_metrics]
            ),
            "temporal_locality_score": safe_mean(
                [r["temporal_locality_score"] for r in row_metrics]
            ),
        },
        "field_accuracy": {
            "combined": aggregate_field_counts(combined_field_counts),
            "original": aggregate_field_counts(original_field_counts),
            "intervened": aggregate_field_counts(intervened_field_counts),
        },
        "accuracy_by_timestep": {
            "combined": aggregate_t_counts(combined_t_counts),
            "original": aggregate_t_counts(original_t_counts),
            "intervened": aggregate_t_counts(intervened_t_counts),
        },
        "by_intervention_type": report_by_intervention_type,
        "mismatch_summary": {
            "total_mismatches": len(all_mismatches),
            "by_field": dict(mismatch_by_field),
            "by_variant": dict(mismatch_by_variant),
            "by_intervention_type": dict(mismatch_by_intervention_type),
        },
    }

    write_jsonl(ROW_METRICS_PATH, row_metrics)
    write_jsonl(MISMATCHES_PATH, all_mismatches)
    write_json(REPORT_PATH, report)

    return report


def main() -> None:
    report = evaluate()

    print("\n=== SILVER TEMPORAL VS GOLD TEMPORAL EVALUATION ===")
    print(f"Gold: {GOLD_PATH}")
    print(f"Silver: {SILVER_PATH}")
    print(f"Gold rows: {report['gold_rows']}")
    print(f"Silver rows: {report['silver_rows']}")
    print(f"Evaluated rows: {report['evaluated_rows']}")
    print(f"Missing in silver: {len(report['missing_in_silver'])}")
    print(f"Missing in gold: {len(report['missing_in_gold'])}")
    print(f"Length issues: {len(report['length_issues'])}")

    print("\n=== MAIN METRICS ===")
    for key, value in report["main_metrics"].items():
        if value is None:
            print(f"{key}: None")
        else:
            print(f"{key}: {value:.4f}")

    print("\n=== FIELD ACCURACY — COMBINED ===")
    for field, value in report["field_accuracy"]["combined"].items():
        if value is None:
            print(f"{field}: None")
        else:
            print(f"{field}: {value:.4f}")

    print("\n=== BY INTERVENTION TYPE ===")
    for intervention_type, metrics in report["by_intervention_type"].items():
        print(f"\n{intervention_type}")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    print("\n=== MISMATCH SUMMARY ===")
    print(f"Total mismatches: {report['mismatch_summary']['total_mismatches']}")
    print(f"By field: {report['mismatch_summary']['by_field']}")
    print(f"By variant: {report['mismatch_summary']['by_variant']}")
    print(f"By intervention type: {report['mismatch_summary']['by_intervention_type']}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Report: {REPORT_PATH}")
    print(f"Row metrics: {ROW_METRICS_PATH}")
    print(f"Mismatches: {MISMATCHES_PATH}")

    if report["missing_in_silver"] or report["missing_in_gold"] or report["length_issues"]:
        print("\n⚠️ Evaluation completed, but inspect missing rows or length issues.")
    else:
        print("\n✅ Evaluation completed cleanly.")


if __name__ == "__main__":
    main()