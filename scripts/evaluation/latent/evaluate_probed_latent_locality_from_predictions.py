#!/usr/bin/env python3

import json
from pathlib import Path
from collections import defaultdict, Counter
from typing import Any, Dict, List, Tuple, Optional


PREDICTIONS_PATH = Path("outputs/evaluation/latent_state_probe_predictions.jsonl")

OUTPUT_REPORT = Path("outputs/evaluation/probed_latent_locality_from_predictions_report.json")
OUTPUT_PREFIX_STATES = Path("outputs/evaluation/probed_latent_prefix_states_from_predictions.jsonl")
OUTPUT_LOCALITY_ROWS = Path("outputs/evaluation/probed_latent_locality_from_predictions_rows.jsonl")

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

NULL_LABEL = "__NULL__"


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


def denormalize_label(label: Any) -> Any:
    if label == NULL_LABEL:
        return None

    return label


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if not clean:
        return None

    return sum(clean) / len(clean)


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "None"

    return f"{value:.4f}"


def reconstruct_prefix_states(prediction_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped = {}

    for row in prediction_rows:
        key = (
            row["prefix_id"],
            row["sequence_id"],
            row["intervention_id"],
            row["intervention_type"],
            row["variant"],
            int(row["t"]),
        )

        if key not in grouped:
            grouped[key] = {
                "prefix_id": row["prefix_id"],
                "sequence_id": row["sequence_id"],
                "intervention_id": row["intervention_id"],
                "intervention_type": row["intervention_type"],
                "variant": row["variant"],
                "t": int(row["t"]),
                "true_temporal_state": {},
                "probed_temporal_state": {},
                "field_correct": {},
                "all_true_labels_seen_in_train": {},
            }

        field = row["field"]

        grouped[key]["true_temporal_state"][field] = denormalize_label(row["true_label"])
        grouped[key]["probed_temporal_state"][field] = denormalize_label(row["pred_label"])
        grouped[key]["field_correct"][field] = bool(row.get("correct"))
        grouped[key]["all_true_labels_seen_in_train"][field] = bool(
            row.get("true_label_seen_in_train")
        )

    prefix_states = list(grouped.values())

    # Sanity check: each reconstructed prefix should have all 7 fields.
    bad_rows = []

    for row in prefix_states:
        true_fields = set(row["true_temporal_state"].keys())
        pred_fields = set(row["probed_temporal_state"].keys())

        missing_true = set(STATE_FIELDS) - true_fields
        missing_pred = set(STATE_FIELDS) - pred_fields

        if missing_true or missing_pred:
            bad_rows.append({
                "prefix_id": row["prefix_id"],
                "missing_true": sorted(missing_true),
                "missing_pred": sorted(missing_pred),
            })

    if bad_rows:
        raise ValueError(f"Some prefix states are incomplete. First bad rows: {bad_rows[:5]}")

    return sorted(
        prefix_states,
        key=lambda r: (r["intervention_id"], r["variant"], r["t"]),
    )


def evaluate_state_accuracy(prefix_states: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = 0
    correct = 0

    field_total = Counter()
    field_correct = Counter()

    static_total = 0
    static_correct = 0

    dynamic_total = 0
    dynamic_correct = 0

    by_variant = defaultdict(lambda: {"correct": 0, "total": 0})
    by_intervention_type = defaultdict(lambda: {"correct": 0, "total": 0})
    by_timestep = defaultdict(lambda: {"correct": 0, "total": 0})

    mismatches = []

    for row in prefix_states:
        true_state = row["true_temporal_state"]
        pred_state = row["probed_temporal_state"]

        for field in STATE_FIELDS:
            true_value = true_state.get(field)
            pred_value = pred_state.get(field)

            total += 1
            field_total[field] += 1

            by_variant[row["variant"]]["total"] += 1
            by_intervention_type[row["intervention_type"]]["total"] += 1
            by_timestep[str(row["t"])]["total"] += 1

            if field in STATIC_FIELDS:
                static_total += 1

            if field in DYNAMIC_FIELDS:
                dynamic_total += 1

            if true_value == pred_value:
                correct += 1
                field_correct[field] += 1

                by_variant[row["variant"]]["correct"] += 1
                by_intervention_type[row["intervention_type"]]["correct"] += 1
                by_timestep[str(row["t"])]["correct"] += 1

                if field in STATIC_FIELDS:
                    static_correct += 1

                if field in DYNAMIC_FIELDS:
                    dynamic_correct += 1
            else:
                mismatches.append({
                    "prefix_id": row["prefix_id"],
                    "sequence_id": row["sequence_id"],
                    "intervention_id": row["intervention_id"],
                    "intervention_type": row["intervention_type"],
                    "variant": row["variant"],
                    "t": row["t"],
                    "field": field,
                    "true_value": true_value,
                    "pred_value": pred_value,
                })

    def acc(obj):
        if obj["total"] == 0:
            return None
        return obj["correct"] / obj["total"]

    return {
        "overall_accuracy": correct / total if total else None,
        "static_field_accuracy": static_correct / static_total if static_total else None,
        "dynamic_field_accuracy": dynamic_correct / dynamic_total if dynamic_total else None,
        "field_accuracy": {
            field: field_correct[field] / field_total[field]
            if field_total[field]
            else None
            for field in STATE_FIELDS
        },
        "accuracy_by_variant": {
            key: acc(value)
            for key, value in by_variant.items()
        },
        "accuracy_by_intervention_type": {
            key: acc(value)
            for key, value in by_intervention_type.items()
        },
        "accuracy_by_timestep": {
            key: acc(value)
            for key, value in sorted(by_timestep.items(), key=lambda x: int(x[0]))
        },
        "total_comparisons": total,
        "total_mismatches": len(mismatches),
        "mismatch_summary": {
            "by_field": dict(Counter(m["field"] for m in mismatches)),
            "by_variant": dict(Counter(m["variant"] for m in mismatches)),
            "by_intervention_type": dict(Counter(m["intervention_type"] for m in mismatches)),
            "by_timestep": dict(Counter(str(m["t"]) for m in mismatches)),
        },
    }


def index_prefix_states(prefix_states: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}

    for row in prefix_states:
        key = (
            row["intervention_id"],
            row["variant"],
            int(row["t"]),
        )

        if key in index:
            raise ValueError(f"Duplicate prefix key: {key}")

        index[key] = row

    return index


def evaluate_locality(prefix_states: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    index = index_prefix_states(prefix_states)

    intervention_ids = sorted({
        row["intervention_id"]
        for row in prefix_states
    })

    locality_rows = []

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

            intervention_type = original_row["intervention_type"]
            sequence_id = original_row["sequence_id"]

            gold_original = original_row["true_temporal_state"]
            gold_intervened = intervened_row["true_temporal_state"]

            pred_original = original_row["probed_temporal_state"]
            pred_intervened = intervened_row["probed_temporal_state"]

            pair_target_total = 0
            pair_target_correct = 0
            pair_target_change_detect_total = 0
            pair_target_change_detect_correct = 0

            pair_constant_total = 0
            pair_constant_correct = 0

            pair_all_total = 0
            pair_all_correct = 0

            for field in STATE_FIELDS:
                gold_original_value = gold_original.get(field)
                gold_intervened_value = gold_intervened.get(field)

                pred_original_value = pred_original.get(field)
                pred_intervened_value = pred_intervened.get(field)

                all_total += 1
                pair_all_total += 1

                if gold_original_value != gold_intervened_value:
                    target_total += 1
                    target_change_detect_total += 1

                    pair_target_total += 1
                    pair_target_change_detect_total += 1

                    if pred_intervened_value == gold_intervened_value:
                        target_correct += 1
                        all_correct += 1

                        pair_target_correct += 1
                        pair_all_correct += 1

                    if pred_original_value != pred_intervened_value:
                        target_change_detect_correct += 1
                        pair_target_change_detect_correct += 1

                else:
                    constant_total += 1
                    pair_constant_total += 1

                    if pred_original_value == pred_intervened_value:
                        constant_correct += 1
                        all_correct += 1

                        pair_constant_correct += 1
                        pair_all_correct += 1

            locality_row = {
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "intervention_type": intervention_type,
                "t": t,
                "target_temporal_accuracy": (
                    pair_target_correct / pair_target_total
                    if pair_target_total
                    else None
                ),
                "target_change_detection_accuracy": (
                    pair_target_change_detect_correct / pair_target_change_detect_total
                    if pair_target_change_detect_total
                    else None
                ),
                "constant_temporal_preservation_accuracy": (
                    pair_constant_correct / pair_constant_total
                    if pair_constant_total
                    else None
                ),
                "temporal_locality_score": (
                    pair_all_correct / pair_all_total
                    if pair_all_total
                    else None
                ),
                "target_temporal_total": pair_target_total,
                "constant_temporal_total": pair_constant_total,
            }

            locality_rows.append(locality_row)

            for metric in [
                "target_temporal_accuracy",
                "target_change_detection_accuracy",
                "constant_temporal_preservation_accuracy",
                "temporal_locality_score",
            ]:
                by_intervention_type[intervention_type][metric].append(locality_row[metric])
                by_timestep[str(t)][metric].append(locality_row[metric])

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
        "prefix_pair_count": len(locality_rows),
        "missing_pairs_count": len(missing_pairs),
        "missing_pairs_first_25": missing_pairs[:25],
        "by_intervention_type": {
            intervention_type: {
                metric: safe_mean(values)
                for metric, values in metrics.items()
            }
            for intervention_type, metrics in sorted(by_intervention_type.items())
        },
        "by_timestep": {
            t: {
                metric: safe_mean(values)
                for metric, values in metrics.items()
            }
            for t, metrics in sorted(by_timestep.items(), key=lambda x: int(x[0]))
        },
    }

    return summary, locality_rows


def main() -> None:
    prediction_rows = read_jsonl(PREDICTIONS_PATH)

    prefix_states = reconstruct_prefix_states(prediction_rows)

    state_accuracy = evaluate_state_accuracy(prefix_states)
    locality_summary, locality_rows = evaluate_locality(prefix_states)

    report = {
        "input_predictions_path": str(PREDICTIONS_PATH),
        "num_prediction_field_rows": len(prediction_rows),
        "num_reconstructed_prefix_states": len(prefix_states),
        "state_accuracy": state_accuracy,
        "locality": locality_summary,
        "interpretation_hint": {
            "what_this_tests": (
                "This reconstructs full structured states from previously trained probe predictions, "
                "then evaluates whether those probed latent states preserve intervention locality."
            ),
            "important_caution": (
                "This uses only the prior probe predictions. It does not retrain probes. "
                "It evaluates the test split produced by train_latent_state_probes.py."
            ),
        },
    }

    write_json(OUTPUT_REPORT, report)
    write_jsonl(OUTPUT_PREFIX_STATES, prefix_states)
    write_jsonl(OUTPUT_LOCALITY_ROWS, locality_rows)

    print("\n=== PROBED LATENT LOCALITY FROM EXISTING PREDICTIONS ===")
    print(f"Input predictions: {PREDICTIONS_PATH}")
    print(f"Prediction field rows: {len(prediction_rows)}")
    print(f"Reconstructed prefix states: {len(prefix_states)}")

    print("\n=== PROBED STATE ACCURACY ===")
    print(f"Overall accuracy: {fmt(state_accuracy['overall_accuracy'])}")
    print(f"Static field accuracy: {fmt(state_accuracy['static_field_accuracy'])}")
    print(f"Dynamic field accuracy: {fmt(state_accuracy['dynamic_field_accuracy'])}")

    print("\nField accuracy:")
    for field, value in state_accuracy["field_accuracy"].items():
        print(f"  {field}: {fmt(value)}")

    print("\n=== PROBED LATENT TEMPORAL LOCALITY ===")
    print(f"Prefix pairs: {locality_summary['prefix_pair_count']}")
    print(f"Missing pairs: {locality_summary['missing_pairs_count']}")
    print(f"Target temporal accuracy: {fmt(locality_summary['target_temporal_accuracy'])}")
    print(f"Target change detection accuracy: {fmt(locality_summary['target_change_detection_accuracy'])}")
    print(f"Constant temporal preservation accuracy: {fmt(locality_summary['constant_temporal_preservation_accuracy'])}")
    print(f"Temporal locality score: {fmt(locality_summary['temporal_locality_score'])}")

    print("\n=== LOCALITY BY INTERVENTION TYPE ===")
    for intervention_type, metrics in locality_summary["by_intervention_type"].items():
        print(f"\n{intervention_type}")
        print(f"  target_temporal_accuracy: {fmt(metrics.get('target_temporal_accuracy'))}")
        print(f"  target_change_detection_accuracy: {fmt(metrics.get('target_change_detection_accuracy'))}")
        print(f"  constant_temporal_preservation_accuracy: {fmt(metrics.get('constant_temporal_preservation_accuracy'))}")
        print(f"  temporal_locality_score: {fmt(metrics.get('temporal_locality_score'))}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Report: {OUTPUT_REPORT}")
    print(f"Prefix states: {OUTPUT_PREFIX_STATES}")
    print(f"Locality rows: {OUTPUT_LOCALITY_ROWS}")

    print("\n✅ Probed latent locality evaluation from existing predictions completed.")


if __name__ == "__main__":
    main()