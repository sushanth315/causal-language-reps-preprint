#!/usr/bin/env python3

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


EMBEDDINGS_PATH = Path("data/processed/gold_temporal_prefix_embeddings.jsonl")
REAL_OOF_PREDICTIONS_PATH = Path("outputs/evaluation/probed_latent_oof_field_predictions.jsonl")

OUTPUT_REPORT = Path("outputs/evaluation/shuffled_probe_baseline_report.json")
OUTPUT_PREDICTIONS = Path("outputs/evaluation/shuffled_probe_baseline_predictions.jsonl")

RANDOM_SEED = 42
NUM_FOLDS = 5
NUM_SHUFFLE_RUNS = 3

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


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    raise KeyError(
        "Could not find temporal_state in embedding row. "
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


def safe_std(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if isinstance(v, (int, float))]

    if len(clean) <= 1:
        return 0.0

    mean_value = sum(clean) / len(clean)
    variance = sum((x - mean_value) ** 2 for x in clean) / len(clean)

    return variance ** 0.5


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

        if row.get("sequence_id") in train_sequence_ids:
            X_train.append(embedding)
            y_train.append(label)
            train_meta.append(meta)

        elif row.get("sequence_id") in test_sequence_ids:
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


def load_real_oof_predictions(path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)

    clean_rows = []

    for row in rows:
        clean_rows.append({
            "baseline_type": "real_oof_probe",
            "fold": row.get("fold"),
            "prefix_id": row.get("prefix_id"),
            "sequence_id": row.get("sequence_id"),
            "intervention_id": row.get("intervention_id"),
            "intervention_type": row.get("intervention_type"),
            "variant": row.get("variant"),
            "t": row.get("t"),
            "field": row.get("field"),
            "true_label": row.get("true_label"),
            "pred_label": row.get("pred_label"),
            "correct": bool(row.get("correct")),
            "true_label_seen_in_train": row.get("true_label_seen_in_train"),
            "shuffle_run": None,
        })

    return clean_rows


def run_majority_and_shuffled_baselines(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    folds = make_sequence_folds(rows, NUM_FOLDS)
    all_sequence_ids = set().union(*folds)

    prediction_rows = []

    print("\n=== SHUFFLED-LABEL / MAJORITY PROBE BASELINE ===")
    print(f"Embedding rows: {len(rows)}")
    print(f"Sequence IDs: {len(all_sequence_ids)}")
    print(f"Folds: {NUM_FOLDS}")
    print(f"Shuffle runs: {NUM_SHUFFLE_RUNS}")

    for fold_idx, test_sequence_ids in enumerate(folds, start=1):
        train_sequence_ids = all_sequence_ids - test_sequence_ids

        print(f"\nFold {fold_idx}/{NUM_FOLDS}")
        print(f"  train sequence IDs: {len(train_sequence_ids)}")
        print(f"  test sequence IDs: {len(test_sequence_ids)}")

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

            train_counts = Counter(y_train)

            if not y_train or not y_test:
                print(f"  {field}: skipped empty train/test")
                continue

            majority_label = train_counts.most_common(1)[0][0]
            train_classes = set(train_counts.keys())

            # Majority baseline
            for meta, true_label in zip(test_meta, y_test):
                prediction_rows.append({
                    "baseline_type": "majority_train_label",
                    "fold": fold_idx,
                    "prefix_id": meta["prefix_id"],
                    "sequence_id": meta["sequence_id"],
                    "intervention_id": meta["intervention_id"],
                    "intervention_type": meta["intervention_type"],
                    "variant": meta["variant"],
                    "t": meta["t"],
                    "field": field,
                    "true_label": true_label,
                    "pred_label": majority_label,
                    "correct": majority_label == true_label,
                    "true_label_seen_in_train": true_label in train_classes,
                    "shuffle_run": None,
                })

            # Shuffled-label probes
            for shuffle_run in range(1, NUM_SHUFFLE_RUNS + 1):
                rng = random.Random(
                    RANDOM_SEED
                    + 1000 * fold_idx
                    + 100 * shuffle_run
                    + hash(field) % 97
                )

                y_train_shuffled = list(y_train)
                rng.shuffle(y_train_shuffled)

                model = train_probe(X_train, y_train_shuffled)

                if model is None:
                    pred_labels = [majority_label for _ in y_test]
                else:
                    pred_labels = list(model.predict(X_test))

                for meta, true_label, pred_label in zip(test_meta, y_test, pred_labels):
                    prediction_rows.append({
                        "baseline_type": "shuffled_label_probe",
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
                        "shuffle_run": shuffle_run,
                    })

            print(
                f"  {field}: train_classes={len(train_counts)}, "
                f"majority={majority_label}"
            )

    return prediction_rows


def summarize_predictions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_baseline_field = defaultdict(list)

    for row in rows:
        key = (row["baseline_type"], row["field"])
        by_baseline_field[key].append(row)

    field_results = {}

    for (baseline_type, field), group in sorted(by_baseline_field.items()):
        y_true = [row["true_label"] for row in group]
        y_pred = [row["pred_label"] for row in group]

        labels_union = sorted(set(y_true) | set(y_pred))

        accuracy = safe_metric(accuracy_score, y_true, y_pred)
        balanced_accuracy = safe_metric(balanced_accuracy_score, y_true, y_pred)
        macro_f1 = safe_metric(
            f1_score,
            y_true,
            y_pred,
            average="macro",
            labels=labels_union,
            zero_division=0,
        )

        seen_rate = safe_mean([
            1.0 if row.get("true_label_seen_in_train") else 0.0
            for row in group
        ])

        field_results.setdefault(field, {})
        field_results[field][baseline_type] = {
            "num_rows": len(group),
            "num_true_classes": len(set(y_true)),
            "num_pred_classes": len(set(y_pred)),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "true_label_seen_in_train_rate": seen_rate,
        }

    # Aggregate shuffled runs per field and overall.
    comparison_rows = []

    for field in STATE_FIELDS:
        result = field_results.get(field, {})

        real = result.get("real_oof_probe", {})
        majority = result.get("majority_train_label", {})
        shuffled = result.get("shuffled_label_probe", {})

        comparison_rows.append({
            "field": field,
            "field_type": "static" if field in STATIC_FIELDS else "dynamic",
            "real_accuracy": real.get("accuracy"),
            "majority_accuracy": majority.get("accuracy"),
            "shuffled_accuracy": shuffled.get("accuracy"),
            "real_macro_f1": real.get("macro_f1"),
            "majority_macro_f1": majority.get("macro_f1"),
            "shuffled_macro_f1": shuffled.get("macro_f1"),
            "real_minus_majority_accuracy": (
                real.get("accuracy") - majority.get("accuracy")
                if real.get("accuracy") is not None and majority.get("accuracy") is not None
                else None
            ),
            "real_minus_shuffled_accuracy": (
                real.get("accuracy") - shuffled.get("accuracy")
                if real.get("accuracy") is not None and shuffled.get("accuracy") is not None
                else None
            ),
        })

    def avg_metric(rows_: List[Dict[str, Any]], key: str) -> Optional[float]:
        return safe_mean([row.get(key) for row in rows_])

    static_rows = [row for row in comparison_rows if row["field_type"] == "static"]
    dynamic_rows = [row for row in comparison_rows if row["field_type"] == "dynamic"]

    summary = {
        "field_results": field_results,
        "comparison_rows": comparison_rows,
        "averages": {
            "overall": {
                "real_accuracy": avg_metric(comparison_rows, "real_accuracy"),
                "majority_accuracy": avg_metric(comparison_rows, "majority_accuracy"),
                "shuffled_accuracy": avg_metric(comparison_rows, "shuffled_accuracy"),
                "real_macro_f1": avg_metric(comparison_rows, "real_macro_f1"),
                "majority_macro_f1": avg_metric(comparison_rows, "majority_macro_f1"),
                "shuffled_macro_f1": avg_metric(comparison_rows, "shuffled_macro_f1"),
            },
            "static": {
                "real_accuracy": avg_metric(static_rows, "real_accuracy"),
                "majority_accuracy": avg_metric(static_rows, "majority_accuracy"),
                "shuffled_accuracy": avg_metric(static_rows, "shuffled_accuracy"),
                "real_macro_f1": avg_metric(static_rows, "real_macro_f1"),
                "majority_macro_f1": avg_metric(static_rows, "majority_macro_f1"),
                "shuffled_macro_f1": avg_metric(static_rows, "shuffled_macro_f1"),
            },
            "dynamic": {
                "real_accuracy": avg_metric(dynamic_rows, "real_accuracy"),
                "majority_accuracy": avg_metric(dynamic_rows, "majority_accuracy"),
                "shuffled_accuracy": avg_metric(dynamic_rows, "shuffled_accuracy"),
                "real_macro_f1": avg_metric(dynamic_rows, "real_macro_f1"),
                "majority_macro_f1": avg_metric(dynamic_rows, "majority_macro_f1"),
                "shuffled_macro_f1": avg_metric(dynamic_rows, "shuffled_macro_f1"),
            },
        },
    }

    return summary


def main() -> None:
    embedding_rows = read_jsonl(EMBEDDINGS_PATH)

    real_rows = load_real_oof_predictions(REAL_OOF_PREDICTIONS_PATH)
    baseline_rows = run_majority_and_shuffled_baselines(embedding_rows)

    all_rows = real_rows + baseline_rows

    summary = summarize_predictions(all_rows)

    report = {
        "embeddings_path": str(EMBEDDINGS_PATH),
        "real_oof_predictions_path": str(REAL_OOF_PREDICTIONS_PATH),
        "random_seed": RANDOM_SEED,
        "num_folds": NUM_FOLDS,
        "num_shuffle_runs": NUM_SHUFFLE_RUNS,
        "num_prediction_rows": len(all_rows),
        "summary": summary,
        "interpretation_hint": {
            "what_this_tests": (
                "This tests whether the strong real OOF probe results depend on real relationships "
                "between embeddings and labels. Shuffled-label probes break that relationship while "
                "keeping the same embeddings, label distribution, folds, and model class."
            ),
            "expected_result": (
                "If real probes are meaningful, real OOF accuracy should be much higher than shuffled-label "
                "probe accuracy and majority-class accuracy, especially for low-cardinality temporal fields."
            ),
        },
    }

    write_jsonl(OUTPUT_PREDICTIONS, all_rows)
    write_json(OUTPUT_REPORT, report)

    print("\n=== SHUFFLED PROBE BASELINE SUMMARY ===")
    print(f"Output predictions: {OUTPUT_PREDICTIONS}")
    print(f"Output report: {OUTPUT_REPORT}")

    print("\nField comparison:")
    print(
        f"{'field':<24} "
        f"{'real_acc':>9} "
        f"{'majority':>9} "
        f"{'shuffled':>9} "
        f"{'real-shuf':>10} "
        f"{'real_f1':>9} "
        f"{'shuf_f1':>9}"
    )

    for row in summary["comparison_rows"]:
        print(
            f"{row['field']:<24} "
            f"{fmt(row['real_accuracy']):>9} "
            f"{fmt(row['majority_accuracy']):>9} "
            f"{fmt(row['shuffled_accuracy']):>9} "
            f"{fmt(row['real_minus_shuffled_accuracy']):>10} "
            f"{fmt(row['real_macro_f1']):>9} "
            f"{fmt(row['shuffled_macro_f1']):>9}"
        )

    print("\nAverages:")
    for group_name, metrics in summary["averages"].items():
        print(f"\n{group_name}")
        print(f"  real_accuracy: {fmt(metrics['real_accuracy'])}")
        print(f"  majority_accuracy: {fmt(metrics['majority_accuracy'])}")
        print(f"  shuffled_accuracy: {fmt(metrics['shuffled_accuracy'])}")
        print(f"  real_macro_f1: {fmt(metrics['real_macro_f1'])}")
        print(f"  shuffled_macro_f1: {fmt(metrics['shuffled_macro_f1'])}")

    print("\n✅ Shuffled-label probe baseline completed.")


if __name__ == "__main__":
    main()