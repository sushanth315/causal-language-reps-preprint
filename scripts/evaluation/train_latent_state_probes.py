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

REPORT_PATH = Path("outputs/evaluation/latent_state_probe_report.json")
PREDICTIONS_PATH = Path("outputs/evaluation/latent_state_probe_predictions.jsonl")

RANDOM_SEED = 42
TRAIN_RATIO = 0.8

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


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    return {}


def group_split(rows: List[Dict[str, Any]]) -> Tuple[set, set]:
    """
    Split by sequence_id to reduce leakage.

    This prevents prefixes from the same sequence appearing in both train and test.
    """
    sequence_ids = sorted({
        row.get("sequence_id")
        for row in rows
        if row.get("sequence_id") is not None
    })

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(sequence_ids)

    split_idx = int(len(sequence_ids) * TRAIN_RATIO)

    train_ids = set(sequence_ids[:split_idx])
    test_ids = set(sequence_ids[split_idx:])

    return train_ids, test_ids


def safe_metric(metric_fn, y_true, y_pred, **kwargs) -> Optional[float]:
    try:
        return float(metric_fn(y_true, y_pred, **kwargs))
    except Exception:
        return None


def train_probe_for_field(
    rows: List[Dict[str, Any]],
    field: str,
    train_sequence_ids: set,
    test_sequence_ids: set,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    X_train = []
    y_train = []
    train_meta = []

    X_test = []
    y_test = []
    test_meta = []

    all_labels = []

    for row in rows:
        embedding = row.get("embedding")
        state = get_state(row)

        if not isinstance(embedding, list) or not embedding:
            continue

        label = normalize_label(state.get(field))
        all_labels.append(label)

        item_meta = {
            "prefix_id": row.get("prefix_id"),
            "sequence_id": row.get("sequence_id"),
            "intervention_id": row.get("intervention_id"),
            "intervention_type": row.get("intervention_type"),
            "variant": row.get("variant"),
            "t": row.get("t"),
            "field": field,
            "true_label": label,
        }

        sequence_id = row.get("sequence_id")

        if sequence_id in train_sequence_ids:
            X_train.append(embedding)
            y_train.append(label)
            train_meta.append(item_meta)
        elif sequence_id in test_sequence_ids:
            X_test.append(embedding)
            y_test.append(label)
            test_meta.append(item_meta)

    label_counts_total = Counter(all_labels)
    label_counts_train = Counter(y_train)
    label_counts_test = Counter(y_test)

    result = {
        "field": field,
        "field_type": "static" if field in STATIC_FIELDS else "dynamic",
        "trained": False,
        "num_total_rows": len(all_labels),
        "num_train_rows": len(y_train),
        "num_test_rows": len(y_test),
        "num_total_classes": len(label_counts_total),
        "num_train_classes": len(label_counts_train),
        "num_test_classes": len(label_counts_test),
        "total_class_counts": dict(label_counts_total),
        "train_class_counts": dict(label_counts_train),
        "test_class_counts": dict(label_counts_test),
    }

    predictions = []

    if len(y_train) == 0 or len(y_test) == 0:
        result["reason"] = "empty train or test split"
        return result, predictions

    if len(label_counts_train) < 2:
        result["reason"] = "fewer than 2 train classes"
        return result, predictions

    X_train_np = np.array(X_train, dtype=np.float32)
    X_test_np = np.array(X_test, dtype=np.float32)

    train_classes = set(label_counts_train.keys())
    test_classes = set(label_counts_test.keys())
    unseen_test_classes = sorted(test_classes - train_classes)

    unseen_test_mask = [
        label not in train_classes
        for label in y_test
    ]

    unseen_test_count = sum(1 for x in unseen_test_mask if x)
    unseen_test_label_rate = unseen_test_count / len(y_test) if y_test else 0.0

    majority_label = label_counts_train.most_common(1)[0][0]
    majority_predictions = [majority_label for _ in y_test]

    # Balanced class_weight helps avoid a high score caused only by dominant NULL or common labels.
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
    y_pred = list(model.predict(X_test_np))

    labels_union = sorted(set(y_test) | set(y_pred))

    test_accuracy = safe_metric(accuracy_score, y_test, y_pred)
    test_balanced_accuracy = safe_metric(balanced_accuracy_score, y_test, y_pred)
    test_macro_f1 = safe_metric(
        f1_score,
        y_test,
        y_pred,
        average="macro",
        labels=labels_union,
        zero_division=0,
    )

    majority_accuracy = safe_metric(accuracy_score, y_test, majority_predictions)
    majority_balanced_accuracy = safe_metric(balanced_accuracy_score, y_test, majority_predictions)
    majority_macro_f1 = safe_metric(
        f1_score,
        y_test,
        majority_predictions,
        average="macro",
        labels=sorted(set(y_test) | set(majority_predictions)),
        zero_division=0,
    )

    seen_indices = [
        i for i, label in enumerate(y_test)
        if label in train_classes
    ]

    if seen_indices:
        y_test_seen = [y_test[i] for i in seen_indices]
        y_pred_seen = [y_pred[i] for i in seen_indices]
        seen_label_accuracy = safe_metric(accuracy_score, y_test_seen, y_pred_seen)
        seen_label_macro_f1 = safe_metric(
            f1_score,
            y_test_seen,
            y_pred_seen,
            average="macro",
            labels=sorted(set(y_test_seen) | set(y_pred_seen)),
            zero_division=0,
        )
    else:
        seen_label_accuracy = None
        seen_label_macro_f1 = None

    result.update({
        "trained": True,
        "embedding_dim": int(X_train_np.shape[1]),
        "unseen_test_classes": unseen_test_classes,
        "unseen_test_label_rate": unseen_test_label_rate,
        "test_accuracy": test_accuracy,
        "test_balanced_accuracy": test_balanced_accuracy,
        "test_macro_f1": test_macro_f1,
        "seen_label_test_accuracy": seen_label_accuracy,
        "seen_label_test_macro_f1": seen_label_macro_f1,
        "majority_baseline_accuracy": majority_accuracy,
        "majority_baseline_balanced_accuracy": majority_balanced_accuracy,
        "majority_baseline_macro_f1": majority_macro_f1,
        "accuracy_improvement_over_majority": (
            test_accuracy - majority_accuracy
            if test_accuracy is not None and majority_accuracy is not None
            else None
        ),
        "macro_f1_improvement_over_majority": (
            test_macro_f1 - majority_macro_f1
            if test_macro_f1 is not None and majority_macro_f1 is not None
            else None
        ),
    })

    for meta, pred_label in zip(test_meta, y_pred):
        pred_row = dict(meta)
        pred_row["pred_label"] = pred_label
        pred_row["correct"] = pred_label == meta["true_label"]
        pred_row["true_label_seen_in_train"] = meta["true_label"] in train_classes
        predictions.append(pred_row)

    return result, predictions


def aggregate_summary(field_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    trained_results = [
        result for result in field_results.values()
        if result.get("trained")
    ]

    static_results = [
        result for result in trained_results
        if result.get("field_type") == "static"
    ]

    dynamic_results = [
        result for result in trained_results
        if result.get("field_type") == "dynamic"
    ]

    def avg_metric(results: List[Dict[str, Any]], metric: str) -> Optional[float]:
        values = [
            result.get(metric)
            for result in results
            if result.get(metric) is not None
        ]

        if not values:
            return None

        return sum(values) / len(values)

    return {
        "num_trained_fields": len(trained_results),
        "static_avg_accuracy": avg_metric(static_results, "test_accuracy"),
        "static_avg_macro_f1": avg_metric(static_results, "test_macro_f1"),
        "dynamic_avg_accuracy": avg_metric(dynamic_results, "test_accuracy"),
        "dynamic_avg_macro_f1": avg_metric(dynamic_results, "test_macro_f1"),
        "overall_avg_accuracy": avg_metric(trained_results, "test_accuracy"),
        "overall_avg_macro_f1": avg_metric(trained_results, "test_macro_f1"),
    }


def main() -> None:
    rows = read_jsonl(EMBEDDINGS_PATH)

    train_sequence_ids, test_sequence_ids = group_split(rows)

    field_results = {}
    all_predictions = []

    print("\n=== LATENT STATE PROBE TRAINING ===")
    print(f"Embeddings: {EMBEDDINGS_PATH}")
    print(f"Rows: {len(rows)}")
    print(f"Train sequence IDs: {len(train_sequence_ids)}")
    print(f"Test sequence IDs: {len(test_sequence_ids)}")
    print(f"Random seed: {RANDOM_SEED}")

    for field in STATE_FIELDS:
        print(f"\nTraining probe for field: {field}")

        result, predictions = train_probe_for_field(
            rows=rows,
            field=field,
            train_sequence_ids=train_sequence_ids,
            test_sequence_ids=test_sequence_ids,
        )

        field_results[field] = result
        all_predictions.extend(predictions)

        if result.get("trained"):
            print(f"  trained: True")
            print(f"  classes total/train/test: {result['num_total_classes']}/{result['num_train_classes']}/{result['num_test_classes']}")
            print(f"  test_accuracy: {result['test_accuracy']:.4f}")
            print(f"  test_balanced_accuracy: {result['test_balanced_accuracy']:.4f}")
            print(f"  test_macro_f1: {result['test_macro_f1']:.4f}")
            print(f"  majority_baseline_accuracy: {result['majority_baseline_accuracy']:.4f}")
            print(f"  accuracy_improvement_over_majority: {result['accuracy_improvement_over_majority']:.4f}")
            print(f"  unseen_test_label_rate: {result['unseen_test_label_rate']:.4f}")
        else:
            print(f"  trained: False")
            print(f"  reason: {result.get('reason')}")

    summary = aggregate_summary(field_results)

    report = {
        "embeddings_path": str(EMBEDDINGS_PATH),
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO,
        "num_rows": len(rows),
        "num_train_sequence_ids": len(train_sequence_ids),
        "num_test_sequence_ids": len(test_sequence_ids),
        "state_fields": STATE_FIELDS,
        "static_fields": STATIC_FIELDS,
        "dynamic_fields": DYNAMIC_FIELDS,
        "summary": summary,
        "field_results": field_results,
        "interpretation_hint": {
            "what_this_tests": (
                "This tests whether gold temporal state variables are linearly decodable "
                "from latent prefix embeddings."
            ),
            "important_caution": (
                "High probe accuracy means the information is present in the embedding. "
                "It does not mean the embedding changes locally or causally under intervention."
            ),
        },
    }

    write_json(REPORT_PATH, report)
    write_jsonl(PREDICTIONS_PATH, all_predictions)

    print("\n=== SUMMARY ===")
    print(f"Trained fields: {summary['num_trained_fields']}")
    print(f"Static avg accuracy: {summary['static_avg_accuracy']:.4f}")
    print(f"Static avg macro F1: {summary['static_avg_macro_f1']:.4f}")
    print(f"Dynamic avg accuracy: {summary['dynamic_avg_accuracy']:.4f}")
    print(f"Dynamic avg macro F1: {summary['dynamic_avg_macro_f1']:.4f}")
    print(f"Overall avg accuracy: {summary['overall_avg_accuracy']:.4f}")
    print(f"Overall avg macro F1: {summary['overall_avg_macro_f1']:.4f}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Report: {REPORT_PATH}")
    print(f"Predictions: {PREDICTIONS_PATH}")

    print("\n✅ Latent state probe training completed.")


if __name__ == "__main__":
    main()