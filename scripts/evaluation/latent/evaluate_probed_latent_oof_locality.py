#!/usr/bin/env python3

import json
import random
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


EMBEDDINGS_PATH = Path("data/processed/gold_temporal_prefix_embeddings.jsonl")

OUTPUT_REPORT = Path("outputs/evaluation/probed_latent_oof_locality_report.json")
OUTPUT_FIELD_PREDICTIONS = Path("outputs/evaluation/probed_latent_oof_field_predictions.jsonl")
OUTPUT_PREFIX_STATES = Path("outputs/evaluation/probed_latent_oof_prefix_states.jsonl")
OUTPUT_LOCALITY_ROWS = Path("outputs/evaluation/probed_latent_oof_locality_rows.jsonl")

RANDOM_SEED = 42
NUM_FOLDS = 5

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


def normalize_label(value: Any) -> str:
    if value is None:
        return NULL_LABEL

    if isinstance(value, str):
        value = value.strip()
        return value if value else NULL_LABEL

    return str(value)


def denormalize_label(label: Any) -> Any:
    if label == NULL_LABEL:
        return None

    return label


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    return {}


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if not clean:
        return None

    return sum(clean) / len(clean)


def safe_metric(metric_fn, y_true, y_pred, **kwargs) -> Optional[float]:
    try:
        return float(metric_fn(y_true, y_pred, **kwargs))
    except Exception:
        return None


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "None"

    return f"{value:.4f}"


def make_sequence_folds(rows: List[Dict[str, Any]], num_folds: int) -> List[set]:
    sequence_ids = sorted({
        row.get("sequence_id")
        for row in rows
        if row.get("sequence_id") is not None
    })

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(sequence_ids)

    folds = [set() for _ in range(num_folds)]

    for idx, sequence_id in enumerate(sequence_ids):
        folds[idx % num_folds].add(sequence_id)

    return folds


def train_probe(
    rows: List[Dict[str, Any]],
    field: str,
    train_sequence_ids: set,
) -> Tuple[Optional[Pipeline], Dict[str, Any]]:
    X_train = []
    y_train = []

    for row in rows:
        if row.get("sequence_id") not in train_sequence_ids:
            continue

        embedding = row.get("embedding")

        if not isinstance(embedding, list) or not embedding:
            continue

        state = get_state(row)
        label = normalize_label(state.get(field))

        X_train.append(embedding)
        y_train.append(label)

    train_counts = Counter(y_train)

    info = {
        "field": field,
        "field_type": "static" if field in STATIC_FIELDS else "dynamic",
        "trained": False,
        "num_train_rows": len(y_train),
        "num_train_classes": len(train_counts),
        "train_class_counts": dict(train_counts),
    }

    if len(y_train) == 0:
        info["reason"] = "empty train set"
        return None, info

    if len(train_counts) < 2:
        info["reason"] = "fewer than 2 train classes"
        return None, info

    X_train_np = np.array(X_train, dtype=np.float32)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )),
    ])

    model.fit(X_train_np, y_train)

    info["trained"] = True
    info["embedding_dim"] = int(X_train_np.shape[1])

    return model, info


def predict_fold(
    rows: List[Dict[str, Any]],
    fold_idx: int,
    test_sequence_ids: set,
    train_sequence_ids: set,
    models: Dict[str, Optional[Pipeline]],
    train_infos: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    prediction_rows = []

    for row in rows:
        if row.get("sequence_id") not in test_sequence_ids:
            continue

        embedding = row.get("embedding")

        if not isinstance(embedding, list) or not embedding:
            continue

        true_state = get_state(row)

        for field in STATE_FIELDS:
            true_label = normalize_label(true_state.get(field))
            model = models.get(field)
            train_classes = set(train_infos[field].get("train_class_counts", {}).keys())

            if model is None:
                pred_label = NULL_LABEL
            else:
                pred_label = model.predict(np.array([embedding], dtype=np.float32))[0]

            prediction_rows.append({
                "fold": fold_idx,
                "prefix_id": row.get("prefix_id"),
                "sequence_id": row.get("sequence_id"),
                "intervention_id": row.get("intervention_id"),
                "intervention_type": row.get("intervention_type"),
                "variant": row.get("variant"),
                "t": row.get("t"),
                "field": field,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": pred_label == true_label,
                "true_label_seen_in_train": true_label in train_classes,
            })

    return prediction_rows


def reconstruct_prefix_states(field_predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped = {}

    for row in field_predictions:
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
                "true_label_seen_in_train": {},
            }

        field = row["field"]

        grouped[key]["true_temporal_state"][field] = denormalize_label(row["true_label"])
        grouped[key]["probed_temporal_state"][field] = denormalize_label(row["pred_label"])
        grouped[key]["field_correct"][field] = bool(row["correct"])
        grouped[key]["true_label_seen_in_train"][field] = bool(row["true_label_seen_in_train"])

    prefix_states = list(grouped.values())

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
        raise ValueError(f"Incomplete reconstructed prefix states. First bad rows: {bad_rows[:5]}")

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


def summarize_field_predictions(field_predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_field = defaultdict(list)

    for row in field_predictions:
        by_field[row["field"]].append(row)

    field_results = {}

    for field, rows in by_field.items():
        y_true = [row["true_label"] for row in rows]
        y_pred = [row["pred_label"] for row in rows]

        labels_union = sorted(set(y_true) | set(y_pred))

        train_seen_rate = safe_mean([
            1.0 if row["true_label_seen_in_train"] else 0.0
            for row in rows
        ])

        majority_label = Counter(y_true).most_common(1)[0][0]
        majority_pred = [majority_label for _ in y_true]

        field_results[field] = {
            "field_type": "static" if field in STATIC_FIELDS else "dynamic",
            "num_rows": len(rows),
            "num_classes_true": len(set(y_true)),
            "accuracy": safe_metric(accuracy_score, y_true, y_pred),
            "balanced_accuracy": safe_metric(balanced_accuracy_score, y_true, y_pred),
            "macro_f1": safe_metric(
                f1_score,
                y_true,
                y_pred,
                average="macro",
                labels=labels_union,
                zero_division=0,
            ),
            "majority_baseline_accuracy": safe_metric(accuracy_score, y_true, majority_pred),
            "true_label_seen_in_train_rate": train_seen_rate,
        }

    return field_results


def main() -> None:
    rows = read_jsonl(EMBEDDINGS_PATH)
    folds = make_sequence_folds(rows, NUM_FOLDS)

    all_sequence_ids = set().union(*folds)
    all_field_predictions = []
    fold_reports = []

    print("\n=== OUT-OF-FOLD PROBED LATENT LOCALITY ===")
    print(f"Embeddings: {EMBEDDINGS_PATH}")
    print(f"Rows: {len(rows)}")
    print(f"Sequence IDs: {len(all_sequence_ids)}")
    print(f"Folds: {NUM_FOLDS}")
    print(f"Random seed: {RANDOM_SEED}")

    for fold_idx, test_sequence_ids in enumerate(folds, start=1):
        train_sequence_ids = all_sequence_ids - test_sequence_ids

        print(f"\n=== FOLD {fold_idx}/{NUM_FOLDS} ===")
        print(f"Train sequence IDs: {len(train_sequence_ids)}")
        print(f"Test sequence IDs: {len(test_sequence_ids)}")

        models = {}
        train_infos = {}

        for field in STATE_FIELDS:
            model, info = train_probe(
                rows=rows,
                field=field,
                train_sequence_ids=train_sequence_ids,
            )

            models[field] = model
            train_infos[field] = info

            if info["trained"]:
                print(f"  {field}: trained, classes={info['num_train_classes']}")
            else:
                print(f"  {field}: not trained, reason={info.get('reason')}")

        fold_predictions = predict_fold(
            rows=rows,
            fold_idx=fold_idx,
            test_sequence_ids=test_sequence_ids,
            train_sequence_ids=train_sequence_ids,
            models=models,
            train_infos=train_infos,
        )

        all_field_predictions.extend(fold_predictions)

        fold_reports.append({
            "fold": fold_idx,
            "num_train_sequence_ids": len(train_sequence_ids),
            "num_test_sequence_ids": len(test_sequence_ids),
            "num_field_predictions": len(fold_predictions),
            "train_infos": train_infos,
        })

        print(f"Field predictions written for fold: {len(fold_predictions)}")

    prefix_states = reconstruct_prefix_states(all_field_predictions)
    state_accuracy = evaluate_state_accuracy(prefix_states)
    locality_summary, locality_rows = evaluate_locality(prefix_states)
    field_probe_metrics = summarize_field_predictions(all_field_predictions)

    report = {
        "embeddings_path": str(EMBEDDINGS_PATH),
        "random_seed": RANDOM_SEED,
        "num_folds": NUM_FOLDS,
        "num_embedding_rows": len(rows),
        "num_sequence_ids": len(all_sequence_ids),
        "num_field_predictions": len(all_field_predictions),
        "num_reconstructed_prefix_states": len(prefix_states),
        "num_expected_prefix_states": len(rows),
        "prefix_state_count_match": len(prefix_states) == len(rows),
        "fold_reports": fold_reports,
        "field_probe_metrics": field_probe_metrics,
        "state_accuracy": state_accuracy,
        "locality": locality_summary,
        "interpretation_hint": {
            "what_this_tests": (
                "This performs sequence-level K-fold out-of-fold probe prediction. "
                "Each prefix receives probe predictions from a model that did not train on that sequence. "
                "This gives full-dataset probed latent locality without train leakage."
            ),
            "main_use": (
                "Use this as the main probed-latent locality result, not the earlier single held-out split result."
            ),
        },
    }

    write_json(OUTPUT_REPORT, report)
    write_jsonl(OUTPUT_FIELD_PREDICTIONS, all_field_predictions)
    write_jsonl(OUTPUT_PREFIX_STATES, prefix_states)
    write_jsonl(OUTPUT_LOCALITY_ROWS, locality_rows)

    print("\n=== OUT-OF-FOLD PROBED STATE ACCURACY ===")
    print(f"Field predictions: {len(all_field_predictions)}")
    print(f"Reconstructed prefix states: {len(prefix_states)}")
    print(f"Prefix state count match: {len(prefix_states) == len(rows)}")
    print(f"Overall accuracy: {fmt(state_accuracy['overall_accuracy'])}")
    print(f"Static field accuracy: {fmt(state_accuracy['static_field_accuracy'])}")
    print(f"Dynamic field accuracy: {fmt(state_accuracy['dynamic_field_accuracy'])}")

    print("\nField accuracy:")
    for field, value in state_accuracy["field_accuracy"].items():
        print(f"  {field}: {fmt(value)}")

    print("\n=== OUT-OF-FOLD PROBED LATENT LOCALITY ===")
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
    print(f"Field predictions: {OUTPUT_FIELD_PREDICTIONS}")
    print(f"Prefix states: {OUTPUT_PREFIX_STATES}")
    print(f"Locality rows: {OUTPUT_LOCALITY_ROWS}")

    print("\n✅ Out-of-fold probed latent locality evaluation completed.")


if __name__ == "__main__":
    main()