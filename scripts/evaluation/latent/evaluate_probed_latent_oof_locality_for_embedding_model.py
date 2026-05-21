#!/usr/bin/env python3

import argparse
import json
import random
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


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
RANDOM_SEED = 42
NUM_FOLDS = 5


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


def normalize_label(value: Any) -> str:
    if value is None:
        return NULL_LABEL

    if isinstance(value, str):
        value = value.strip()
        return value if value else NULL_LABEL

    return str(value)


def denormalize_label(value: str) -> Optional[str]:
    if value == NULL_LABEL:
        return None

    return value


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    state = row.get("state")

    if isinstance(state, dict):
        return state

    raise KeyError(
        "Could not find temporal_state/state in row. "
        f"Available keys: {sorted(row.keys())}"
    )


def safe_metric(metric_fn, y_true, y_pred, **kwargs) -> Optional[float]:
    try:
        return float(metric_fn(y_true, y_pred, **kwargs))
    except Exception:
        return None


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if isinstance(v, (int, float))]

    if not clean:
        return None

    return sum(clean) / len(clean)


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


def get_train_test_for_field(
    rows: List[Dict[str, Any]],
    field: str,
    train_sequence_ids: set,
    test_sequence_ids: set,
) -> Tuple[np.ndarray, List[str], List[Dict[str, Any]], np.ndarray, List[str], List[Dict[str, Any]]]:
    X_train = []
    y_train = []
    train_meta = []

    X_test = []
    y_test = []
    test_meta = []

    for row in rows:
        embedding = row.get("embedding")

        if not isinstance(embedding, list) or not embedding:
            continue

        sequence_id = row.get("sequence_id")
        state = get_state(row)
        label = normalize_label(state.get(field))

        meta = {
            "prefix_id": row.get("prefix_id"),
            "sequence_id": row.get("sequence_id"),
            "intervention_id": row.get("intervention_id"),
            "intervention_type": row.get("intervention_type"),
            "variant": row.get("variant"),
            "t": row.get("t"),
            "field": field,
            "true_label": label,
        }

        if sequence_id in train_sequence_ids:
            X_train.append(embedding)
            y_train.append(label)
            train_meta.append(meta)

        elif sequence_id in test_sequence_ids:
            X_test.append(embedding)
            y_test.append(label)
            test_meta.append(meta)

    return (
        np.array(X_train, dtype=np.float32),
        y_train,
        train_meta,
        np.array(X_test, dtype=np.float32),
        y_test,
        test_meta,
    )


def train_probe(X_train: np.ndarray, y_train: List[str]) -> Optional[Pipeline]:
    label_counts = Counter(y_train)

    if len(y_train) == 0:
        return None

    if len(label_counts) < 2:
        return None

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

    model.fit(X_train, y_train)

    return model


def build_oof_predictions(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    folds = make_sequence_folds(rows, NUM_FOLDS)
    all_sequence_ids = set().union(*folds)

    prediction_rows = []

    print("\n=== OUT-OF-FOLD PROBE TRAINING ===")
    print(f"Rows: {len(rows)}")
    print(f"Sequence IDs: {len(all_sequence_ids)}")
    print(f"Folds: {NUM_FOLDS}")
    print(f"Random seed: {RANDOM_SEED}")

    for fold_idx, test_sequence_ids in enumerate(folds, start=1):
        train_sequence_ids = all_sequence_ids - test_sequence_ids

        print(f"\n=== FOLD {fold_idx}/{NUM_FOLDS} ===")
        print(f"Train sequence IDs: {len(train_sequence_ids)}")
        print(f"Test sequence IDs: {len(test_sequence_ids)}")

        fold_prediction_count = 0

        for field in STATE_FIELDS:
            (
                X_train,
                y_train,
                train_meta,
                X_test,
                y_test,
                test_meta,
            ) = get_train_test_for_field(
                rows=rows,
                field=field,
                train_sequence_ids=train_sequence_ids,
                test_sequence_ids=test_sequence_ids,
            )

            train_classes = set(y_train)
            model = train_probe(X_train, y_train)

            if model is None:
                majority_label = Counter(y_train).most_common(1)[0][0] if y_train else NULL_LABEL
                pred_labels = [majority_label for _ in y_test]
                trained = False
            else:
                pred_labels = list(model.predict(X_test))
                trained = True

            print(
                f"  {field}: "
                f"{'trained' if trained else 'fallback'}, "
                f"classes={len(train_classes)}"
            )

            for meta, true_label, pred_label in zip(test_meta, y_test, pred_labels):
                prediction_rows.append({
                    "fold": fold_idx,
                    "prefix_id": meta["prefix_id"],
                    "sequence_id": meta["sequence_id"],
                    "intervention_id": meta["intervention_id"],
                    "intervention_type": meta["intervention_type"],
                    "variant": meta["variant"],
                    "t": meta["t"],
                    "field": field,
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "correct": pred_label == true_label,
                    "true_label_seen_in_train": true_label in train_classes,
                })

                fold_prediction_count += 1

        print(f"Field predictions written for fold: {fold_prediction_count}")

    return prediction_rows


def summarize_field_accuracy(prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_field = defaultdict(list)

    for row in prediction_rows:
        by_field[row["field"]].append(row)

    field_accuracy = {}
    field_balanced_accuracy = {}
    field_macro_f1 = {}
    field_rows = {}

    for field, group in sorted(by_field.items()):
        y_true = [row["true_label"] for row in group]
        y_pred = [row["pred_label"] for row in group]

        labels_union = sorted(set(y_true) | set(y_pred))

        field_accuracy[field] = safe_metric(accuracy_score, y_true, y_pred)
        field_balanced_accuracy[field] = safe_metric(balanced_accuracy_score, y_true, y_pred)
        field_macro_f1[field] = safe_metric(
            f1_score,
            y_true,
            y_pred,
            average="macro",
            labels=labels_union,
            zero_division=0,
        )
        field_rows[field] = len(group)

    static_acc = safe_mean([
        field_accuracy.get(field)
        for field in STATIC_FIELDS
    ])

    dynamic_acc = safe_mean([
        field_accuracy.get(field)
        for field in DYNAMIC_FIELDS
    ])

    overall_acc = safe_mean([
        field_accuracy.get(field)
        for field in STATE_FIELDS
    ])

    static_f1 = safe_mean([
        field_macro_f1.get(field)
        for field in STATIC_FIELDS
    ])

    dynamic_f1 = safe_mean([
        field_macro_f1.get(field)
        for field in DYNAMIC_FIELDS
    ])

    overall_f1 = safe_mean([
        field_macro_f1.get(field)
        for field in STATE_FIELDS
    ])

    return {
        "num_field_prediction_rows": len(prediction_rows),
        "overall_accuracy": overall_acc,
        "static_field_accuracy": static_acc,
        "dynamic_field_accuracy": dynamic_acc,
        "overall_macro_f1": overall_f1,
        "static_macro_f1": static_f1,
        "dynamic_macro_f1": dynamic_f1,
        "field_accuracy": field_accuracy,
        "field_balanced_accuracy": field_balanced_accuracy,
        "field_macro_f1": field_macro_f1,
        "field_rows": field_rows,
    }


def reconstruct_prefix_states(
    prediction_rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    grouped = defaultdict(dict)
    meta_by_prefix = {}

    for row in prediction_rows:
        prefix_id = row["prefix_id"]
        field = row["field"]

        grouped[prefix_id][field] = {
            "true": row["true_label"],
            "pred": row["pred_label"],
        }

        if prefix_id not in meta_by_prefix:
            meta_by_prefix[prefix_id] = {
                "prefix_id": row["prefix_id"],
                "sequence_id": row["sequence_id"],
                "intervention_id": row["intervention_id"],
                "intervention_type": row["intervention_type"],
                "variant": row["variant"],
                "t": row["t"],
                "fold": row["fold"],
            }

    prefix_state_rows = []

    for prefix_id, field_map in grouped.items():
        if not all(field in field_map for field in STATE_FIELDS):
            missing = [
                field for field in STATE_FIELDS
                if field not in field_map
            ]
            raise ValueError(f"Prefix {prefix_id} missing fields: {missing}")

        true_state = {
            field: denormalize_label(field_map[field]["true"])
            for field in STATE_FIELDS
        }

        pred_state = {
            field: denormalize_label(field_map[field]["pred"])
            for field in STATE_FIELDS
        }

        out = dict(meta_by_prefix[prefix_id])
        out["true_state"] = true_state
        out["pred_state"] = pred_state

        prefix_state_rows.append(out)

    return sorted(
        prefix_state_rows,
        key=lambda r: (
            str(r["intervention_id"]),
            str(r["variant"]),
            int(r["t"]),
        )
    )


def build_prefix_state_index(prefix_state_rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}

    for row in prefix_state_rows:
        key = (
            str(row["intervention_id"]),
            str(row["variant"]),
            int(row["t"]),
        )

        if key in index:
            raise ValueError(f"Duplicate prefix-state key: {key}")

        index[key] = row

    return index


def evaluate_locality(prefix_state_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    index = build_prefix_state_index(prefix_state_rows)

    intervention_ids = sorted({
        key[0]
        for key in index.keys()
    })

    locality_rows = []
    missing_pairs = 0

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

            true_original = original["true_state"]
            true_intervened = intervened["true_state"]
            pred_original = original["pred_state"]
            pred_intervened = intervened["pred_state"]

            for field in STATE_FIELDS:
                gold_changed = true_original.get(field) != true_intervened.get(field)

                pred_changed = pred_original.get(field) != pred_intervened.get(field)

                target_temporal_correct = None
                target_change_detected = None
                constant_preserved = None
                locality_correct = None

                if gold_changed:
                    target_temporal_correct = pred_intervened.get(field) == true_intervened.get(field)
                    target_change_detected = pred_changed
                    locality_correct = target_temporal_correct
                else:
                    constant_preserved = not pred_changed
                    locality_correct = constant_preserved

                locality_rows.append({
                    "sequence_id": original.get("sequence_id"),
                    "intervention_id": intervention_id,
                    "intervention_type": original.get("intervention_type"),
                    "t": t,
                    "field": field,
                    "gold_changed": gold_changed,
                    "pred_changed": pred_changed,
                    "true_original": true_original.get(field),
                    "true_intervened": true_intervened.get(field),
                    "pred_original": pred_original.get(field),
                    "pred_intervened": pred_intervened.get(field),
                    "target_temporal_correct": target_temporal_correct,
                    "target_change_detected": target_change_detected,
                    "constant_preserved": constant_preserved,
                    "locality_correct": locality_correct,
                })

    def summarize(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        target_rows = [
            row for row in group
            if row["gold_changed"]
        ]

        constant_rows = [
            row for row in group
            if not row["gold_changed"]
        ]

        target_temporal_accuracy = safe_mean([
            1.0 if row["target_temporal_correct"] else 0.0
            for row in target_rows
        ])

        target_change_detection_accuracy = safe_mean([
            1.0 if row["target_change_detected"] else 0.0
            for row in target_rows
        ])

        constant_temporal_preservation_accuracy = safe_mean([
            1.0 if row["constant_preserved"] else 0.0
            for row in constant_rows
        ])

        temporal_locality_score = safe_mean([
            1.0 if row["locality_correct"] else 0.0
            for row in group
        ])

        return {
            "num_rows": len(group),
            "target_rows": len(target_rows),
            "constant_rows": len(constant_rows),
            "target_temporal_accuracy": target_temporal_accuracy,
            "target_change_detection_accuracy": target_change_detection_accuracy,
            "constant_temporal_preservation_accuracy": constant_temporal_preservation_accuracy,
            "temporal_locality_score": temporal_locality_score,
        }

    by_type = defaultdict(list)

    for row in locality_rows:
        by_type[row["intervention_type"]].append(row)

    report = summarize(locality_rows)
    report["prefix_pairs"] = len(locality_rows) // len(STATE_FIELDS)
    report["missing_pairs"] = missing_pairs
    report["by_intervention_type"] = {
        intervention_type: summarize(group)
        for intervention_type, group in sorted(by_type.items())
    }

    return report, locality_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings",
        required=True,
        help="Path to temporal prefix embeddings JSONL",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Short name used for output files, e.g. all_minilm_l6_v2",
    )

    args = parser.parse_args()

    embeddings_path = Path(args.embeddings)
    name = args.name

    output_report = Path(f"outputs/evaluation/{name}_probed_latent_oof_locality_report.json")
    output_predictions = Path(f"outputs/evaluation/{name}_probed_latent_oof_field_predictions.jsonl")
    output_prefix_states = Path(f"outputs/evaluation/{name}_probed_latent_oof_prefix_states.jsonl")
    output_locality_rows = Path(f"outputs/evaluation/{name}_probed_latent_oof_locality_rows.jsonl")

    print("\n=== OOF PROBED LATENT LOCALITY FOR EMBEDDING MODEL ===")
    print(f"Embeddings: {embeddings_path}")
    print(f"Name: {name}")

    embedding_rows = read_jsonl(embeddings_path)

    embedding_dims = Counter(
        len(row["embedding"])
        for row in embedding_rows
        if isinstance(row.get("embedding"), list)
    )

    model_names = Counter(
        row.get("embedding_model", "unknown")
        for row in embedding_rows
    )

    print(f"Embedding rows: {len(embedding_rows)}")
    print(f"Embedding dims: {dict(embedding_dims)}")
    print(f"Embedding models: {dict(model_names)}")

    prediction_rows = build_oof_predictions(embedding_rows)
    state_accuracy = summarize_field_accuracy(prediction_rows)

    prefix_state_rows = reconstruct_prefix_states(prediction_rows)
    locality_report, locality_rows = evaluate_locality(prefix_state_rows)

    report = {
        "embeddings_path": str(embeddings_path),
        "name": name,
        "random_seed": RANDOM_SEED,
        "num_folds": NUM_FOLDS,
        "embedding_rows": len(embedding_rows),
        "embedding_dim_counts": dict(embedding_dims),
        "embedding_model_counts": dict(model_names),
        "field_predictions": len(prediction_rows),
        "reconstructed_prefix_states": len(prefix_state_rows),
        "prefix_state_count_match": len(prefix_state_rows) == len(embedding_rows),
        "state_accuracy": state_accuracy,
        "locality": locality_report,
        "outputs": {
            "field_predictions": str(output_predictions),
            "prefix_states": str(output_prefix_states),
            "locality_rows": str(output_locality_rows),
        },
    }

    write_jsonl(output_predictions, prediction_rows)
    write_jsonl(output_prefix_states, prefix_state_rows)
    write_jsonl(output_locality_rows, locality_rows)
    write_json(output_report, report)

    print("\n=== OUT-OF-FOLD PROBED STATE ACCURACY ===")
    print(f"Field predictions: {len(prediction_rows)}")
    print(f"Reconstructed prefix states: {len(prefix_state_rows)}")
    print(f"Prefix state count match: {len(prefix_state_rows) == len(embedding_rows)}")
    print(f"Overall accuracy: {fmt(state_accuracy['overall_accuracy'])}")
    print(f"Static field accuracy: {fmt(state_accuracy['static_field_accuracy'])}")
    print(f"Dynamic field accuracy: {fmt(state_accuracy['dynamic_field_accuracy'])}")

    print("\nField accuracy:")
    for field in STATE_FIELDS:
        print(f"  {field}: {fmt(state_accuracy['field_accuracy'].get(field))}")

    print("\n=== OUT-OF-FOLD PROBED LATENT LOCALITY ===")
    print(f"Prefix pairs: {locality_report['prefix_pairs']}")
    print(f"Missing pairs: {locality_report['missing_pairs']}")
    print(f"Target temporal accuracy: {fmt(locality_report['target_temporal_accuracy'])}")
    print(f"Target change detection accuracy: {fmt(locality_report['target_change_detection_accuracy'])}")
    print(f"Constant temporal preservation accuracy: {fmt(locality_report['constant_temporal_preservation_accuracy'])}")
    print(f"Temporal locality score: {fmt(locality_report['temporal_locality_score'])}")

    print("\n=== LOCALITY BY INTERVENTION TYPE ===")
    for intervention_type, metrics in locality_report["by_intervention_type"].items():
        print(f"\n{intervention_type}")
        print(f"  target_temporal_accuracy: {fmt(metrics['target_temporal_accuracy'])}")
        print(f"  target_change_detection_accuracy: {fmt(metrics['target_change_detection_accuracy'])}")
        print(f"  constant_temporal_preservation_accuracy: {fmt(metrics['constant_temporal_preservation_accuracy'])}")
        print(f"  temporal_locality_score: {fmt(metrics['temporal_locality_score'])}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Report: {output_report}")
    print(f"Field predictions: {output_predictions}")
    print(f"Prefix states: {output_prefix_states}")
    print(f"Locality rows: {output_locality_rows}")

    print("\n✅ OOF probed latent locality evaluation completed.")


if __name__ == "__main__":
    main()