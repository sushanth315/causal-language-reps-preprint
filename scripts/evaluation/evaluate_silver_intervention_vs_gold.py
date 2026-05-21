import json
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

# -----------------------------
# CONFIG
# -----------------------------

GOLD_PATH = Path("data/processed/gold_intervention_dataset.jsonl")
SILVER_PATH = Path("data/processed/silver_intervention_dataset.jsonl")

OUTPUT_REPORT_PATH = Path("outputs/evaluation/silver_intervention_vs_gold_report.json")
OUTPUT_ROW_METRICS_PATH = Path("outputs/evaluation/silver_intervention_vs_gold_row_metrics.jsonl")
OUTPUT_MISMATCHES_PATH = Path("outputs/evaluation/silver_intervention_vs_gold_mismatches.jsonl")

FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]

ALLOWED_INTERVENTION_TYPES = {
    "issue_type_change",
    "state_change",
    "event_removal",
    "temporal_reorder",
}


# -----------------------------
# HELPERS
# -----------------------------

def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON parse error in {path} at line {line_number}: {e}") from e

    return rows


def index_by_intervention_id(rows):
    indexed = {}

    duplicates = []

    for row in rows:
        intervention_id = row.get("intervention_id")
        if intervention_id in indexed:
            duplicates.append(intervention_id)
        indexed[intervention_id] = row

    return indexed, duplicates


def field_accuracy(gold_gt, silver_gt):
    matches = {}
    for field in FIELDS:
        matches[field] = int(gold_gt.get(field) == silver_gt.get(field))

    accuracy = sum(matches.values()) / len(FIELDS)

    return accuracy, matches


def get_gold_changed_and_constant_fields(gold_original, gold_expected):
    changed = []
    constant = []

    for field in FIELDS:
        if gold_original.get(field) != gold_expected.get(field):
            changed.append(field)
        else:
            constant.append(field)

    return changed, constant


def safe_mean(values):
    return mean(values) if values else None


def compare_row(gold_row, silver_row):
    intervention_id = gold_row["intervention_id"]
    sequence_id = gold_row["sequence_id"]
    intervention_type = gold_row["intervention_type"]

    gold_original = gold_row["original_ground_truth"]
    gold_expected = gold_row["expected_ground_truth"]

    silver_original = silver_row["silver_original_ground_truth"]
    silver_expected = silver_row["silver_expected_ground_truth"]

    original_accuracy, original_field_matches = field_accuracy(
        gold_original,
        silver_original,
    )

    intervened_accuracy, intervened_field_matches = field_accuracy(
        gold_expected,
        silver_expected,
    )

    gold_changed_fields, gold_constant_fields = get_gold_changed_and_constant_fields(
        gold_original,
        gold_expected,
    )

    # Target-variable accuracy:
    # Among fields that changed in gold, did silver correctly extract the final/intervened gold value?
    target_correct = {}
    for field in gold_changed_fields:
        target_correct[field] = int(silver_expected.get(field) == gold_expected.get(field))

    target_variable_accuracy = (
        sum(target_correct.values()) / len(gold_changed_fields)
        if gold_changed_fields else None
    )

    # Constant-preservation accuracy:
    # Among fields that should stay constant in gold,
    # did silver keep the field unchanged from silver_original to silver_expected?
    constant_correct = {}
    for field in gold_constant_fields:
        constant_correct[field] = int(silver_original.get(field) == silver_expected.get(field))

    constant_preservation_accuracy = (
        sum(constant_correct.values()) / len(gold_constant_fields)
        if gold_constant_fields else None
    )

    # Locality score:
    # Correct changed fields + correctly preserved constant fields divided by all fields.
    locality_numerator = sum(target_correct.values()) + sum(constant_correct.values())
    locality_score = locality_numerator / len(FIELDS)

    mismatches = []

    for field in FIELDS:
        if gold_original.get(field) != silver_original.get(field):
            mismatches.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "intervention_type": intervention_type,
                "variant": "original",
                "field": field,
                "gold": gold_original.get(field),
                "silver": silver_original.get(field),
            })

        if gold_expected.get(field) != silver_expected.get(field):
            mismatches.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "intervention_type": intervention_type,
                "variant": "intervened",
                "field": field,
                "gold": gold_expected.get(field),
                "silver": silver_expected.get(field),
            })

    return {
        "sequence_id": sequence_id,
        "intervention_id": intervention_id,
        "intervention_type": intervention_type,

        "original_accuracy": original_accuracy,
        "intervened_accuracy": intervened_accuracy,

        "original_field_matches": original_field_matches,
        "intervened_field_matches": intervened_field_matches,

        "gold_changed_fields": gold_changed_fields,
        "gold_constant_fields": gold_constant_fields,

        "target_correct": target_correct,
        "constant_correct": constant_correct,

        "target_variable_accuracy": target_variable_accuracy,
        "constant_preservation_accuracy": constant_preservation_accuracy,
        "locality_score": locality_score,

        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


# -----------------------------
# MAIN
# -----------------------------

def main():
    gold_rows = load_jsonl(GOLD_PATH)
    silver_rows = load_jsonl(SILVER_PATH)

    gold_index, gold_duplicates = index_by_intervention_id(gold_rows)
    silver_index, silver_duplicates = index_by_intervention_id(silver_rows)

    gold_ids = set(gold_index.keys())
    silver_ids = set(silver_index.keys())

    missing_in_silver = sorted(gold_ids - silver_ids)
    extra_in_silver = sorted(silver_ids - gold_ids)

    if gold_duplicates:
        raise ValueError(f"Duplicate intervention_id in gold file: {gold_duplicates[:10]}")

    if silver_duplicates:
        raise ValueError(f"Duplicate intervention_id in silver file: {silver_duplicates[:10]}")

    row_metrics = []
    all_mismatches = []

    original_accuracies = []
    intervened_accuracies = []
    target_accuracies = []
    constant_preservation_accuracies = []
    locality_scores = []

    original_field_correct = Counter()
    intervened_field_correct = Counter()
    original_field_total = Counter()
    intervened_field_total = Counter()

    combined_field_correct = Counter()
    combined_field_total = Counter()

    by_intervention_type = defaultdict(lambda: {
        "count": 0,
        "original_accuracy": [],
        "intervened_accuracy": [],
        "target_variable_accuracy": [],
        "constant_preservation_accuracy": [],
        "locality_score": [],
    })

    target_field_correct = Counter()
    target_field_total = Counter()

    constant_field_correct = Counter()
    constant_field_total = Counter()

    for intervention_id in sorted(gold_ids & silver_ids):
        gold_row = gold_index[intervention_id]
        silver_row = silver_index[intervention_id]

        intervention_type = gold_row.get("intervention_type")
        if intervention_type not in ALLOWED_INTERVENTION_TYPES:
            raise ValueError(f"Invalid intervention_type in gold row {intervention_id}: {intervention_type}")

        metrics = compare_row(gold_row, silver_row)
        row_metrics.append(metrics)
        all_mismatches.extend(metrics["mismatches"])

        original_accuracies.append(metrics["original_accuracy"])
        intervened_accuracies.append(metrics["intervened_accuracy"])

        if metrics["target_variable_accuracy"] is not None:
            target_accuracies.append(metrics["target_variable_accuracy"])

        if metrics["constant_preservation_accuracy"] is not None:
            constant_preservation_accuracies.append(metrics["constant_preservation_accuracy"])

        locality_scores.append(metrics["locality_score"])

        for field, value in metrics["original_field_matches"].items():
            original_field_correct[field] += value
            original_field_total[field] += 1
            combined_field_correct[field] += value
            combined_field_total[field] += 1

        for field, value in metrics["intervened_field_matches"].items():
            intervened_field_correct[field] += value
            intervened_field_total[field] += 1
            combined_field_correct[field] += value
            combined_field_total[field] += 1

        for field, value in metrics["target_correct"].items():
            target_field_correct[field] += value
            target_field_total[field] += 1

        for field, value in metrics["constant_correct"].items():
            constant_field_correct[field] += value
            constant_field_total[field] += 1

        group = by_intervention_type[intervention_type]
        group["count"] += 1
        group["original_accuracy"].append(metrics["original_accuracy"])
        group["intervened_accuracy"].append(metrics["intervened_accuracy"])

        if metrics["target_variable_accuracy"] is not None:
            group["target_variable_accuracy"].append(metrics["target_variable_accuracy"])

        if metrics["constant_preservation_accuracy"] is not None:
            group["constant_preservation_accuracy"].append(metrics["constant_preservation_accuracy"])

        group["locality_score"].append(metrics["locality_score"])

    original_field_accuracy = {
        field: original_field_correct[field] / original_field_total[field]
        for field in FIELDS
    }

    intervened_field_accuracy = {
        field: intervened_field_correct[field] / intervened_field_total[field]
        for field in FIELDS
    }

    combined_field_accuracy = {
        field: combined_field_correct[field] / combined_field_total[field]
        for field in FIELDS
    }

    target_field_accuracy = {
        field: (
            target_field_correct[field] / target_field_total[field]
            if target_field_total[field] > 0 else None
        )
        for field in FIELDS
    }

    constant_field_preservation_accuracy = {
        field: (
            constant_field_correct[field] / constant_field_total[field]
            if constant_field_total[field] > 0 else None
        )
        for field in FIELDS
    }

    by_intervention_type_summary = {}

    for intervention_type, values in by_intervention_type.items():
        by_intervention_type_summary[intervention_type] = {
            "count": values["count"],
            "original_accuracy": safe_mean(values["original_accuracy"]),
            "intervened_accuracy": safe_mean(values["intervened_accuracy"]),
            "target_variable_accuracy": safe_mean(values["target_variable_accuracy"]),
            "constant_preservation_accuracy": safe_mean(values["constant_preservation_accuracy"]),
            "locality_score": safe_mean(values["locality_score"]),
        }

    report = {
        "gold_path": str(GOLD_PATH),
        "silver_path": str(SILVER_PATH),

        "num_gold_rows": len(gold_rows),
        "num_silver_rows": len(silver_rows),
        "num_evaluated_rows": len(row_metrics),

        "missing_in_silver_count": len(missing_in_silver),
        "missing_in_silver": missing_in_silver,

        "extra_in_silver_count": len(extra_in_silver),
        "extra_in_silver": extra_in_silver,

        "metrics": {
            "original_accuracy": safe_mean(original_accuracies),
            "intervened_accuracy": safe_mean(intervened_accuracies),
            "target_variable_accuracy": safe_mean(target_accuracies),
            "constant_preservation_accuracy": safe_mean(constant_preservation_accuracies),
            "locality_score": safe_mean(locality_scores),
        },

        "field_wise_accuracy": {
            "original": original_field_accuracy,
            "intervened": intervened_field_accuracy,
            "combined": combined_field_accuracy,
        },

        "target_field_accuracy": target_field_accuracy,
        "constant_field_preservation_accuracy": constant_field_preservation_accuracy,

        "by_intervention_type": by_intervention_type_summary,

        "mismatch_count": len(all_mismatches),
        "mismatch_count_by_field": dict(Counter(m["field"] for m in all_mismatches)),
        "mismatch_count_by_variant": dict(Counter(m["variant"] for m in all_mismatches)),
        "mismatch_count_by_intervention_type": dict(Counter(m["intervention_type"] for m in all_mismatches)),
    }

    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with OUTPUT_ROW_METRICS_PATH.open("w", encoding="utf-8") as f:
        for row in row_metrics:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with OUTPUT_MISMATCHES_PATH.open("w", encoding="utf-8") as f:
        for row in all_mismatches:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n=== SILVER INTERVENTION VS GOLD EVALUATION ===")
    print(f"Gold: {GOLD_PATH}")
    print(f"Silver: {SILVER_PATH}")
    print(f"Gold rows: {len(gold_rows)}")
    print(f"Silver rows: {len(silver_rows)}")
    print(f"Evaluated rows: {len(row_metrics)}")

    print("\n=== MAIN METRICS ===")
    for key, value in report["metrics"].items():
        print(f"{key}: {value:.4f}" if value is not None else f"{key}: None")

    print("\n=== FIELD-WISE ACCURACY: COMBINED ===")
    for field, value in combined_field_accuracy.items():
        print(f"{field}: {value:.4f}")

    print("\n=== BY INTERVENTION TYPE ===")
    for intervention_type, values in by_intervention_type_summary.items():
        print(intervention_type, values)

    print("\n=== MISMATCH SUMMARY ===")
    print("Mismatch count:", report["mismatch_count"])
    print("By field:", report["mismatch_count_by_field"])
    print("By variant:", report["mismatch_count_by_variant"])
    print("By intervention type:", report["mismatch_count_by_intervention_type"])

    print("\nReports written:")
    print(f"- {OUTPUT_REPORT_PATH}")
    print(f"- {OUTPUT_ROW_METRICS_PATH}")
    print(f"- {OUTPUT_MISMATCHES_PATH}")

    if missing_in_silver:
        print("\n⚠️ Missing silver rows. Check missing_in_silver in report.")

    if extra_in_silver:
        print("\n⚠️ Extra silver rows. Check extra_in_silver in report.")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()