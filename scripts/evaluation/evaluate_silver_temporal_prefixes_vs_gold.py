#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple


GOLD_PREFIX_PATH = Path("data/processed/gold_temporal_prefixes.jsonl")
SILVER_PREFIX_PATH = Path("data/processed/silver_temporal_prefixes.jsonl")

REPORT_PATH = Path("outputs/evaluation/silver_temporal_prefixes_vs_gold_report.json")
ROW_METRICS_PATH = Path("outputs/evaluation/silver_temporal_prefixes_vs_gold_row_metrics.jsonl")
MISMATCHES_PATH = Path("outputs/evaluation/silver_temporal_prefixes_vs_gold_mismatches.jsonl")

EXPECTED_PREFIX_ROWS = 5522

STATE_FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]

STATIC_FIELDS = [
    "room",
    "issue_type",
    "assigned_department",
]

DYNAMIC_FIELDS = [
    "issue_state",
    "resolution_delay",
    "root_cause",
    "guest_sentiment",
]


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


def normalize_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def prefix_key(row: Dict[str, Any]) -> Tuple[str, str, int]:
    return (
        row.get("intervention_id"),
        row.get("variant"),
        int(row.get("t")),
    )


def index_prefix_rows(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}

    for row in rows:
        key = prefix_key(row)

        if key in index:
            raise ValueError(f"Duplicate prefix key found: {key}")

        index[key] = row

    return index


def get_gold_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    return {}


def get_silver_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("silver_temporal_state")

    if isinstance(state, dict):
        return state

    return {}


def get_gold_final(row: Dict[str, Any]) -> Dict[str, Any]:
    final = row.get("final_ground_truth")

    if isinstance(final, dict):
        return final

    return {}


def get_silver_final(row: Dict[str, Any]) -> Dict[str, Any]:
    final = row.get("silver_final_ground_truth")

    if isinstance(final, dict):
        return final

    return {}


def compare_states(
    gold_state: Dict[str, Any],
    silver_state: Dict[str, Any],
    *,
    row_context: Dict[str, Any],
) -> Tuple[float, Dict[str, int], Dict[str, int], List[Dict[str, Any]]]:
    correct = 0
    total = 0

    field_correct = {}
    field_total = {}
    mismatches = []

    for field in STATE_FIELDS:
        gold_value = gold_state.get(field)
        silver_value = silver_state.get(field)

        total += 1
        field_total[field] = 1

        if gold_value == silver_value:
            correct += 1
            field_correct[field] = 1
        else:
            field_correct[field] = 0
            mismatches.append({
                "prefix_id": row_context.get("prefix_id"),
                "sequence_id": row_context.get("sequence_id"),
                "intervention_id": row_context.get("intervention_id"),
                "intervention_type": row_context.get("intervention_type"),
                "variant": row_context.get("variant"),
                "t": row_context.get("t"),
                "field": field,
                "gold_value": gold_value,
                "silver_value": silver_value,
            })

    accuracy = correct / total if total else 0.0

    return accuracy, field_correct, field_total, mismatches


def compare_final_states(
    gold_final: Dict[str, Any],
    silver_final: Dict[str, Any],
    *,
    row_context: Dict[str, Any],
) -> Tuple[float, List[Dict[str, Any]]]:
    correct = 0
    total = 0
    mismatches = []

    for field in STATE_FIELDS:
        gold_value = gold_final.get(field)
        silver_value = silver_final.get(field)

        total += 1

        if gold_value == silver_value:
            correct += 1
        else:
            mismatches.append({
                "prefix_id": row_context.get("prefix_id"),
                "sequence_id": row_context.get("sequence_id"),
                "intervention_id": row_context.get("intervention_id"),
                "intervention_type": row_context.get("intervention_type"),
                "variant": row_context.get("variant"),
                "t": row_context.get("t"),
                "field": field,
                "gold_final_value": gold_value,
                "silver_final_value": silver_value,
            })

    accuracy = correct / total if total else 0.0

    return accuracy, mismatches


def temporal_locality_from_prefix_pairs(
    gold_index: Dict[Tuple[str, str, int], Dict[str, Any]],
    silver_index: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Computes locality at the prefix level.

    For each intervention_id and timestep t where both original and intervened
    prefixes exist:

    - If gold original field != gold intervened field:
        target/change field.
        Check:
          1. silver intervened value equals gold intervened value
          2. silver original value != silver intervened value

    - If gold original field == gold intervened field:
        constant field.
        Check:
          silver original value == silver intervened value
    """

    pair_rows = []

    target_total = 0
    target_correct = 0
    target_change_detect_total = 0
    target_change_detect_correct = 0

    constant_total = 0
    constant_correct = 0

    all_total = 0
    all_correct = 0

    by_intervention_type = defaultdict(lambda: defaultdict(list))
    by_timestep = defaultdict(lambda: defaultdict(list))

    intervention_ids = sorted({
        key[0]
        for key in gold_index.keys()
    })

    for intervention_id in intervention_ids:
        original_gold_keys = [
            key for key in gold_index.keys()
            if key[0] == intervention_id and key[1] == "original"
        ]

        t_values = sorted(key[2] for key in original_gold_keys)

        for t in t_values:
            gold_original_key = (intervention_id, "original", t)
            gold_intervened_key = (intervention_id, "intervened", t)
            silver_original_key = (intervention_id, "original", t)
            silver_intervened_key = (intervention_id, "intervened", t)

            if (
                gold_original_key not in gold_index
                or gold_intervened_key not in gold_index
                or silver_original_key not in silver_index
                or silver_intervened_key not in silver_index
            ):
                continue

            gold_original_row = gold_index[gold_original_key]
            gold_intervened_row = gold_index[gold_intervened_key]
            silver_original_row = silver_index[silver_original_key]
            silver_intervened_row = silver_index[silver_intervened_key]

            intervention_type = gold_original_row.get("intervention_type")
            sequence_id = gold_original_row.get("sequence_id")

            gold_original_state = get_gold_state(gold_original_row)
            gold_intervened_state = get_gold_state(gold_intervened_row)
            silver_original_state = get_silver_state(silver_original_row)
            silver_intervened_state = get_silver_state(silver_intervened_row)

            pair_target_total = 0
            pair_target_correct = 0
            pair_target_change_detect_total = 0
            pair_target_change_detect_correct = 0
            pair_constant_total = 0
            pair_constant_correct = 0
            pair_all_total = 0
            pair_all_correct = 0

            for field in STATE_FIELDS:
                gold_original_value = gold_original_state.get(field)
                gold_intervened_value = gold_intervened_state.get(field)
                silver_original_value = silver_original_state.get(field)
                silver_intervened_value = silver_intervened_state.get(field)

                all_total += 1
                pair_all_total += 1

                if gold_original_value != gold_intervened_value:
                    target_total += 1
                    target_change_detect_total += 1
                    pair_target_total += 1
                    pair_target_change_detect_total += 1

                    if silver_intervened_value == gold_intervened_value:
                        target_correct += 1
                        all_correct += 1
                        pair_target_correct += 1
                        pair_all_correct += 1

                    if silver_original_value != silver_intervened_value:
                        target_change_detect_correct += 1
                        pair_target_change_detect_correct += 1

                else:
                    constant_total += 1
                    pair_constant_total += 1

                    if silver_original_value == silver_intervened_value:
                        constant_correct += 1
                        all_correct += 1
                        pair_constant_correct += 1
                        pair_all_correct += 1

            pair_target_temporal_accuracy = (
                pair_target_correct / pair_target_total
                if pair_target_total
                else None
            )
            pair_target_change_detection_accuracy = (
                pair_target_change_detect_correct / pair_target_change_detect_total
                if pair_target_change_detect_total
                else None
            )
            pair_constant_preservation_accuracy = (
                pair_constant_correct / pair_constant_total
                if pair_constant_total
                else None
            )
            pair_temporal_locality_score = (
                pair_all_correct / pair_all_total
                if pair_all_total
                else None
            )

            pair_row = {
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "intervention_type": intervention_type,
                "t": t,
                "target_temporal_accuracy": pair_target_temporal_accuracy,
                "target_change_detection_accuracy": pair_target_change_detection_accuracy,
                "constant_temporal_preservation_accuracy": pair_constant_preservation_accuracy,
                "temporal_locality_score": pair_temporal_locality_score,
                "target_temporal_total": pair_target_total,
                "constant_temporal_total": pair_constant_total,
            }

            pair_rows.append(pair_row)

            for metric_name in [
                "target_temporal_accuracy",
                "target_change_detection_accuracy",
                "constant_temporal_preservation_accuracy",
                "temporal_locality_score",
            ]:
                by_intervention_type[intervention_type][metric_name].append(pair_row[metric_name])
                by_timestep[str(t)][metric_name].append(pair_row[metric_name])

    summary = {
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
        "prefix_pair_count": len(pair_rows),
        "by_intervention_type": {
            intervention_type: {
                metric_name: safe_mean(values)
                for metric_name, values in metrics.items()
            }
            for intervention_type, metrics in by_intervention_type.items()
        },
        "by_timestep": {
            t: {
                metric_name: safe_mean(values)
                for metric_name, values in metrics.items()
            }
            for t, metrics in by_timestep.items()
        },
    }

    return pair_rows, summary


def evaluate() -> Dict[str, Any]:
    gold_rows = read_jsonl(GOLD_PREFIX_PATH)
    silver_rows = read_jsonl(SILVER_PREFIX_PATH)

    gold_index = index_prefix_rows(gold_rows)
    silver_index = index_prefix_rows(silver_rows)

    gold_keys = set(gold_index.keys())
    silver_keys = set(silver_index.keys())

    missing_in_silver = sorted(list(gold_keys - silver_keys))
    missing_in_gold = sorted(list(silver_keys - gold_keys))

    shared_keys = sorted(list(gold_keys & silver_keys))

    row_metrics = []
    mismatches = []
    final_mismatches = []

    field_correct_counts = Counter()
    field_total_counts = Counter()

    static_correct = 0
    static_total = 0
    dynamic_correct = 0
    dynamic_total = 0

    by_variant = defaultdict(list)
    by_intervention_type = defaultdict(list)
    by_timestep = defaultdict(list)

    final_accuracy_values = []

    prefix_text_mismatches = 0
    metadata_mismatches = []

    for key in shared_keys:
        gold_row = gold_index[key]
        silver_row = silver_index[key]

        intervention_id, variant, t = key

        row_context = {
            "prefix_id": gold_row.get("prefix_id"),
            "sequence_id": gold_row.get("sequence_id"),
            "intervention_id": intervention_id,
            "intervention_type": gold_row.get("intervention_type"),
            "variant": variant,
            "t": t,
        }

        if gold_row.get("sequence_id") != silver_row.get("sequence_id"):
            metadata_mismatches.append({
                **row_context,
                "type": "sequence_id_mismatch",
                "gold_value": gold_row.get("sequence_id"),
                "silver_value": silver_row.get("sequence_id"),
            })

        if gold_row.get("intervention_type") != silver_row.get("intervention_type"):
            metadata_mismatches.append({
                **row_context,
                "type": "intervention_type_mismatch",
                "gold_value": gold_row.get("intervention_type"),
                "silver_value": silver_row.get("intervention_type"),
            })

        if gold_row.get("num_events_in_prefix") != silver_row.get("num_events_in_prefix"):
            metadata_mismatches.append({
                **row_context,
                "type": "num_events_in_prefix_mismatch",
                "gold_value": gold_row.get("num_events_in_prefix"),
                "silver_value": silver_row.get("num_events_in_prefix"),
            })

        if gold_row.get("total_events") != silver_row.get("total_events"):
            metadata_mismatches.append({
                **row_context,
                "type": "total_events_mismatch",
                "gold_value": gold_row.get("total_events"),
                "silver_value": silver_row.get("total_events"),
            })

        if gold_row.get("prefix_text") != silver_row.get("prefix_text"):
            prefix_text_mismatches += 1

        gold_state = get_gold_state(gold_row)
        silver_state = get_silver_state(silver_row)

        accuracy, field_correct, field_total, row_mismatches = compare_states(
            gold_state,
            silver_state,
            row_context=row_context,
        )

        gold_final = get_gold_final(gold_row)
        silver_final = get_silver_final(silver_row)

        final_accuracy, row_final_mismatches = compare_final_states(
            gold_final,
            silver_final,
            row_context=row_context,
        )

        final_accuracy_values.append(final_accuracy)

        for field in STATE_FIELDS:
            field_correct_counts[field] += field_correct[field]
            field_total_counts[field] += field_total[field]

            if field in STATIC_FIELDS:
                static_correct += field_correct[field]
                static_total += field_total[field]

            if field in DYNAMIC_FIELDS:
                dynamic_correct += field_correct[field]
                dynamic_total += field_total[field]

        row_metrics.append({
            **row_context,
            "prefix_temporal_accuracy": accuracy,
            "final_ground_truth_accuracy": final_accuracy,
            "num_mismatches": len(row_mismatches),
            "num_final_mismatches": len(row_final_mismatches),
        })

        mismatches.extend(row_mismatches)
        final_mismatches.extend(row_final_mismatches)

        by_variant[variant].append(accuracy)
        by_intervention_type[gold_row.get("intervention_type")].append(accuracy)
        by_timestep[str(t)].append(accuracy)

    locality_pair_rows, locality_summary = temporal_locality_from_prefix_pairs(
        gold_index=gold_index,
        silver_index=silver_index,
    )

    field_accuracy = {
        field: (
            field_correct_counts[field] / field_total_counts[field]
            if field_total_counts[field]
            else None
        )
        for field in STATE_FIELDS
    }

    mismatch_summary = {
        "total_mismatches": len(mismatches),
        "by_field": dict(Counter(m["field"] for m in mismatches)),
        "by_variant": dict(Counter(m["variant"] for m in mismatches)),
        "by_intervention_type": dict(Counter(m["intervention_type"] for m in mismatches)),
        "by_timestep": dict(Counter(str(m["t"]) for m in mismatches)),
    }

    final_mismatch_summary = {
        "total_final_mismatches": len(final_mismatches),
        "by_field": dict(Counter(m["field"] for m in final_mismatches)),
        "by_variant": dict(Counter(m["variant"] for m in final_mismatches)),
        "by_intervention_type": dict(Counter(m["intervention_type"] for m in final_mismatches)),
    }

    report = {
        "gold_prefix_path": str(GOLD_PREFIX_PATH),
        "silver_prefix_path": str(SILVER_PREFIX_PATH),
        "gold_rows": len(gold_rows),
        "silver_rows": len(silver_rows),
        "expected_prefix_rows": EXPECTED_PREFIX_ROWS,
        "shared_prefix_rows": len(shared_keys),
        "missing_in_silver_count": len(missing_in_silver),
        "missing_in_gold_count": len(missing_in_gold),
        "missing_in_silver_first_25": [str(x) for x in missing_in_silver[:25]],
        "missing_in_gold_first_25": [str(x) for x in missing_in_gold[:25]],
        "metadata_mismatch_count": len(metadata_mismatches),
        "metadata_mismatches_first_25": metadata_mismatches[:25],
        "prefix_text_mismatches": prefix_text_mismatches,
        "main_metrics": {
            "prefix_temporal_accuracy": safe_mean(
                [r["prefix_temporal_accuracy"] for r in row_metrics]
            ),
            "final_ground_truth_accuracy_repeated_over_prefixes": safe_mean(final_accuracy_values),
            "static_field_accuracy": static_correct / static_total if static_total else None,
            "dynamic_field_accuracy": dynamic_correct / dynamic_total if dynamic_total else None,
            "target_temporal_accuracy": locality_summary["target_temporal_accuracy"],
            "target_change_detection_accuracy": locality_summary["target_change_detection_accuracy"],
            "constant_temporal_preservation_accuracy": locality_summary["constant_temporal_preservation_accuracy"],
            "temporal_locality_score": locality_summary["temporal_locality_score"],
        },
        "field_accuracy": field_accuracy,
        "accuracy_by_variant": {
            variant: safe_mean(values)
            for variant, values in by_variant.items()
        },
        "accuracy_by_intervention_type": {
            intervention_type: safe_mean(values)
            for intervention_type, values in by_intervention_type.items()
        },
        "accuracy_by_timestep": {
            t: safe_mean(values)
            for t, values in sorted(by_timestep.items(), key=lambda x: int(x[0]))
        },
        "temporal_locality": locality_summary,
        "mismatch_summary": mismatch_summary,
        "final_mismatch_summary": final_mismatch_summary,
    }

    write_jsonl(ROW_METRICS_PATH, row_metrics)
    write_jsonl(MISMATCHES_PATH, mismatches)
    write_json(REPORT_PATH, report)

    locality_rows_path = Path("outputs/evaluation/silver_temporal_prefixes_vs_gold_locality_rows.jsonl")
    write_jsonl(locality_rows_path, locality_pair_rows)

    return report


def main() -> None:
    report = evaluate()

    print("\n=== SILVER TEMPORAL PREFIXES VS GOLD PREFIXES EVALUATION ===")
    print(f"Gold prefixes: {GOLD_PREFIX_PATH}")
    print(f"Silver prefixes: {SILVER_PREFIX_PATH}")
    print(f"Gold rows: {report['gold_rows']}")
    print(f"Silver rows: {report['silver_rows']}")
    print(f"Expected prefix rows: {report['expected_prefix_rows']}")
    print(f"Shared prefix rows: {report['shared_prefix_rows']}")
    print(f"Missing in silver: {report['missing_in_silver_count']}")
    print(f"Missing in gold: {report['missing_in_gold_count']}")
    print(f"Metadata mismatches: {report['metadata_mismatch_count']}")
    print(f"Prefix text mismatches: {report['prefix_text_mismatches']}")

    print("\n=== MAIN METRICS ===")
    for key, value in report["main_metrics"].items():
        if value is None:
            print(f"{key}: None")
        else:
            print(f"{key}: {value:.4f}")

    print("\n=== FIELD ACCURACY ===")
    for field, value in report["field_accuracy"].items():
        if value is None:
            print(f"{field}: None")
        else:
            print(f"{field}: {value:.4f}")

    print("\n=== ACCURACY BY VARIANT ===")
    for variant, value in report["accuracy_by_variant"].items():
        print(f"{variant}: {value:.4f}")

    print("\n=== ACCURACY BY INTERVENTION TYPE ===")
    for intervention_type, value in report["accuracy_by_intervention_type"].items():
        print(f"{intervention_type}: {value:.4f}")

    print("\n=== ACCURACY BY TIMESTEP ===")
    for t, value in report["accuracy_by_timestep"].items():
        print(f"t={t}: {value:.4f}")

    print("\n=== TEMPORAL LOCALITY BY INTERVENTION TYPE ===")
    for intervention_type, metrics in report["temporal_locality"]["by_intervention_type"].items():
        print(f"\n{intervention_type}")
        for key, value in metrics.items():
            if value is None:
                print(f"  {key}: None")
            else:
                print(f"  {key}: {value:.4f}")

    print("\n=== MISMATCH SUMMARY ===")
    print(f"Total mismatches: {report['mismatch_summary']['total_mismatches']}")
    print(f"By field: {report['mismatch_summary']['by_field']}")
    print(f"By variant: {report['mismatch_summary']['by_variant']}")
    print(f"By intervention type: {report['mismatch_summary']['by_intervention_type']}")
    print(f"By timestep: {report['mismatch_summary']['by_timestep']}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Report: {REPORT_PATH}")
    print(f"Row metrics: {ROW_METRICS_PATH}")
    print(f"Mismatches: {MISMATCHES_PATH}")
    print("Locality rows: outputs/evaluation/silver_temporal_prefixes_vs_gold_locality_rows.jsonl")

    if (
        report["missing_in_silver_count"] == 0
        and report["missing_in_gold_count"] == 0
        and report["metadata_mismatch_count"] == 0
    ):
        print("\n✅ Evaluation completed cleanly.")
    else:
        print("\n⚠️ Evaluation completed, but inspect missing rows or metadata mismatches.")


if __name__ == "__main__":
    main()