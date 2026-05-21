import json
from pathlib import Path
from collections import Counter, defaultdict

# -----------------------------
# CONFIG
# -----------------------------

INPUT_PATH = Path("data/raw/gold_intervention_dataset.jsonl")
OUTPUT_PATH = Path("outputs/validation/gold_intervention_validation_report.json")

ALLOWED_ISSUE_TYPES = {
    "air_conditioning",
    "wifi",
    "housekeeping_towel",
    "billing_refund",
    "noise_security",
}

ALLOWED_ISSUE_STATES = {
    "resolved",
    "partially_resolved",
    "unresolved",
    "pending",
}

ALLOWED_RESOLUTION_DELAYS = {
    "on_time",
    "late",
    "delayed",
}

ALLOWED_DEPARTMENTS = {
    "maintenance",
    "it_support",
    "housekeeping",
    "billing",
    "security",
}

ALLOWED_GUEST_SENTIMENTS = {
    "satisfied",
    "neutral",
    "dissatisfied",
}

ALLOWED_INTERVENTION_TYPES = {
    "issue_type_change",
    "state_change",
    "event_removal",
    "temporal_reorder",
}

EXPECTED_DEPARTMENT_BY_ISSUE = {
    "air_conditioning": "maintenance",
    "wifi": "it_support",
    "housekeeping_towel": "housekeeping",
    "billing_refund": "billing",
    "noise_security": "security",
}

REQUIRED_TOP_LEVEL_FIELDS = {
    "sequence_id",
    "intervention_id",
    "intervention_type",
    "direct_target_variables",
    "expected_downstream_variables",
    "should_remain_constant",
    "original_sequence",
    "intervened_sequence",
    "original_ground_truth",
    "expected_ground_truth",
}

REQUIRED_GT_FIELDS = {
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
}


# -----------------------------
# HELPERS
# -----------------------------

def load_jsonl(path: Path):
    records = []
    json_errors = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                json_errors.append({
                    "line_number": line_number,
                    "error": str(e),
                    "line_preview": line[:200],
                })

    return records, json_errors


def extract_numeric_id(sequence_id: str):
    if not isinstance(sequence_id, str):
        return None

    if not sequence_id.startswith("hotel_"):
        return None

    try:
        return int(sequence_id.replace("hotel_", ""))
    except Exception:
        return None


def validate_sequence(sequence, sequence_id, field_name):
    errors = []

    if not isinstance(sequence, list):
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_not_list",
            "details": type(sequence).__name__,
        })
        return errors

    if not (5 <= len(sequence) <= 7):
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_step_count",
            "details": len(sequence),
        })

    expected_ts = list(range(1, len(sequence) + 1))
    actual_ts = []

    for step in sequence:
        if isinstance(step, dict):
            actual_ts.append(step.get("t"))

    if actual_ts != expected_ts:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_non_continuous_t_values",
            "details": {
                "expected": expected_ts,
                "actual": actual_ts,
            },
        })

    for i, step in enumerate(sequence, start=1):
        if not isinstance(step, dict):
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_step_not_object",
                "details": {"step_index": i},
            })
            continue

        if "t" not in step or "text" not in step:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_step_missing_t_or_text",
                "details": step,
            })

        text = step.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_empty_step_text",
                "details": {"step_index": i},
            })

    return errors


def validate_ground_truth(gt, sequence_id, field_name):
    errors = []

    if not isinstance(gt, dict):
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_not_object",
            "details": type(gt).__name__,
        })
        return errors

    missing_fields = REQUIRED_GT_FIELDS - set(gt.keys())
    if missing_fields:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_missing_fields",
            "details": sorted(missing_fields),
        })
        return errors

    issue_type = gt.get("issue_type")
    issue_state = gt.get("issue_state")
    resolution_delay = gt.get("resolution_delay")
    assigned_department = gt.get("assigned_department")
    guest_sentiment = gt.get("guest_sentiment")
    root_cause = gt.get("root_cause")

    if issue_type not in ALLOWED_ISSUE_TYPES:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_issue_type",
            "details": issue_type,
        })

    if issue_state not in ALLOWED_ISSUE_STATES:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_issue_state",
            "details": issue_state,
        })

    if resolution_delay not in ALLOWED_RESOLUTION_DELAYS:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_resolution_delay",
            "details": resolution_delay,
        })

    if assigned_department not in ALLOWED_DEPARTMENTS:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_assigned_department",
            "details": assigned_department,
        })

    if guest_sentiment not in ALLOWED_GUEST_SENTIMENTS:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_guest_sentiment",
            "details": guest_sentiment,
        })

    expected_department = EXPECTED_DEPARTMENT_BY_ISSUE.get(issue_type)
    if expected_department and assigned_department != expected_department:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_department_mismatch",
            "details": {
                "issue_type": issue_type,
                "assigned_department": assigned_department,
                "expected_department": expected_department,
            },
        })

    if not isinstance(root_cause, str) or not root_cause.strip():
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_empty_root_cause",
            "details": root_cause,
        })
    elif " " in root_cause:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_root_cause_not_snake_case",
            "details": root_cause,
        })

    # Strict label-combination rules
    if issue_state == "resolved":
        if resolution_delay == "delayed":
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "resolved should not use delayed; use on_time or late",
            })

    if issue_state == "partially_resolved":
        if guest_sentiment == "satisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "partially_resolved should not have satisfied sentiment",
            })

    if issue_state == "unresolved":
        if resolution_delay != "delayed":
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "unresolved must use delayed",
            })
        if guest_sentiment != "dissatisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "unresolved must have dissatisfied sentiment",
            })

    if issue_state == "pending":
        if resolution_delay != "delayed":
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "pending must use delayed",
            })
        if guest_sentiment != "dissatisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "pending must have dissatisfied sentiment",
            })

    return errors


def gt_changed_fields(original_gt, expected_gt):
    changed = []

    if not isinstance(original_gt, dict) or not isinstance(expected_gt, dict):
        return changed

    for field in REQUIRED_GT_FIELDS:
        if original_gt.get(field) != expected_gt.get(field):
            changed.append(field)

    return sorted(changed)


def validate_intervention_logic(record):
    errors = []

    sequence_id = record.get("sequence_id", "UNKNOWN")
    intervention_type = record.get("intervention_type")
    original_gt = record.get("original_ground_truth", {})
    expected_gt = record.get("expected_ground_truth", {})

    if intervention_type not in ALLOWED_INTERVENTION_TYPES:
        return errors

    changed = gt_changed_fields(original_gt, expected_gt)

    if intervention_type == "issue_type_change":
        if "issue_type" not in changed:
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_error",
                "details": "issue_type_change must change issue_type",
            })

        if "assigned_department" not in changed:
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_warning",
                "details": "issue_type_change usually changes assigned_department",
            })

        if "root_cause" not in changed:
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_warning",
                "details": "issue_type_change usually changes root_cause",
            })

    elif intervention_type == "state_change":
        if "issue_state" not in changed:
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_error",
                "details": "state_change must change issue_state",
            })

    elif intervention_type == "event_removal":
        if not any(field in changed for field in ["issue_state", "resolution_delay", "guest_sentiment", "root_cause"]):
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_warning",
                "details": "event_removal should affect at least one downstream field",
            })

    elif intervention_type == "temporal_reorder":
        # Temporal reorder may only affect delay/sentiment, but should not usually change issue type/department/root cause.
        forbidden = {"issue_type", "assigned_department", "root_cause"}
        bad_changes = sorted(set(changed) & forbidden)

        if bad_changes:
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_error",
                "details": {
                    "message": "temporal_reorder should not change core issue identity fields",
                    "bad_changes": bad_changes,
                },
            })

        if not any(field in changed for field in ["resolution_delay", "guest_sentiment", "issue_state"]):
            errors.append({
                "sequence_id": sequence_id,
                "type": "intervention_logic_warning",
                "details": "temporal_reorder should usually affect delay, sentiment, or state",
            })

    return errors


def validate_record(record):
    errors = []

    sequence_id = record.get("sequence_id", "UNKNOWN")

    missing_top = REQUIRED_TOP_LEVEL_FIELDS - set(record.keys())
    if missing_top:
        errors.append({
            "sequence_id": sequence_id,
            "type": "missing_top_level_fields",
            "details": sorted(missing_top),
        })
        return errors

    numeric_id = extract_numeric_id(sequence_id)
    if numeric_id is None:
        errors.append({
            "sequence_id": sequence_id,
            "type": "bad_sequence_id_format",
            "details": sequence_id,
        })

    intervention_type = record.get("intervention_type")
    if intervention_type not in ALLOWED_INTERVENTION_TYPES:
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_intervention_type",
            "details": intervention_type,
        })

    for list_field in [
        "direct_target_variables",
        "expected_downstream_variables",
        "should_remain_constant",
    ]:
        if not isinstance(record.get(list_field), list):
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{list_field}_not_list",
                "details": record.get(list_field),
            })

    errors.extend(validate_sequence(record.get("original_sequence"), sequence_id, "original_sequence"))
    errors.extend(validate_sequence(record.get("intervened_sequence"), sequence_id, "intervened_sequence"))

    errors.extend(validate_ground_truth(
        record.get("original_ground_truth"),
        sequence_id,
        "original_ground_truth",
    ))

    errors.extend(validate_ground_truth(
        record.get("expected_ground_truth"),
        sequence_id,
        "expected_ground_truth",
    ))

    errors.extend(validate_intervention_logic(record))

    return errors


# -----------------------------
# MAIN
# -----------------------------

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    records, json_errors = load_jsonl(INPUT_PATH)

    all_errors = []
    sequence_ids = []
    numeric_ids = []

    intervention_type_counts = Counter()
    original_issue_type_counts = Counter()
    expected_issue_type_counts = Counter()

    original_state_counts = Counter()
    expected_state_counts = Counter()

    original_delay_counts = Counter()
    expected_delay_counts = Counter()

    original_sentiment_counts = Counter()
    expected_sentiment_counts = Counter()

    intervention_by_original_issue_type = defaultdict(Counter)
    changed_field_counts = Counter()

    for record in records:
        sequence_id = record.get("sequence_id", "UNKNOWN")
        sequence_ids.append(sequence_id)

        numeric_id = extract_numeric_id(sequence_id)
        if numeric_id is not None:
            numeric_ids.append(numeric_id)

        intervention_type = record.get("intervention_type")
        intervention_type_counts[intervention_type] += 1

        original_gt = record.get("original_ground_truth", {})
        expected_gt = record.get("expected_ground_truth", {})

        if isinstance(original_gt, dict):
            original_issue_type = original_gt.get("issue_type")
            original_issue_type_counts[original_issue_type] += 1
            original_state_counts[original_gt.get("issue_state")] += 1
            original_delay_counts[original_gt.get("resolution_delay")] += 1
            original_sentiment_counts[original_gt.get("guest_sentiment")] += 1

            intervention_by_original_issue_type[original_issue_type][intervention_type] += 1

        if isinstance(expected_gt, dict):
            expected_issue_type_counts[expected_gt.get("issue_type")] += 1
            expected_state_counts[expected_gt.get("issue_state")] += 1
            expected_delay_counts[expected_gt.get("resolution_delay")] += 1
            expected_sentiment_counts[expected_gt.get("guest_sentiment")] += 1

        for field in gt_changed_fields(original_gt, expected_gt):
            changed_field_counts[field] += 1

        all_errors.extend(validate_record(record))

    duplicate_sequence_ids = sorted([
        sid for sid, count in Counter(sequence_ids).items()
        if count > 1
    ])

    missing_ids = []
    if numeric_ids:
        expected_ids = set(range(min(numeric_ids), max(numeric_ids) + 1))
        actual_ids = set(numeric_ids)
        missing_ids = sorted(expected_ids - actual_ids)

    error_type_counts = Counter(error["type"] for error in all_errors)

    # Split hard errors vs warnings
    hard_errors = [
        e for e in all_errors
        if not e["type"].endswith("_warning")
    ]

    warnings = [
        e for e in all_errors
        if e["type"].endswith("_warning")
    ]

    report = {
        "input_path": str(INPUT_PATH),
        "total_records": len(records),

        "json_parse_errors_count": len(json_errors),
        "json_parse_errors": json_errors,

        "duplicate_sequence_ids_count": len(duplicate_sequence_ids),
        "duplicate_sequence_ids": duplicate_sequence_ids,

        "id_min": min(numeric_ids) if numeric_ids else None,
        "id_max": max(numeric_ids) if numeric_ids else None,
        "missing_ids_count": len(missing_ids),
        "missing_ids": missing_ids,

        "counts": {
            "intervention_type": dict(intervention_type_counts),
            "original_issue_type": dict(original_issue_type_counts),
            "expected_issue_type": dict(expected_issue_type_counts),
            "original_issue_state": dict(original_state_counts),
            "expected_issue_state": dict(expected_state_counts),
            "original_resolution_delay": dict(original_delay_counts),
            "expected_resolution_delay": dict(expected_delay_counts),
            "original_guest_sentiment": dict(original_sentiment_counts),
            "expected_guest_sentiment": dict(expected_sentiment_counts),
            "changed_fields": dict(changed_field_counts),
            "intervention_by_original_issue_type": {
                issue_type: dict(counter)
                for issue_type, counter in intervention_by_original_issue_type.items()
            },
        },

        "validation_errors_count": len(all_errors),
        "hard_errors_count": len(hard_errors),
        "warnings_count": len(warnings),
        "validation_error_type_counts": dict(error_type_counts),
        "hard_errors": hard_errors,
        "warnings": warnings,
        "all_validation_messages": all_errors,

        "passed": (
            len(json_errors) == 0
            and len(duplicate_sequence_ids) == 0
            and len(missing_ids) == 0
            and len(hard_errors) == 0
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== GOLD INTERVENTION DATASET VALIDATION ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Records: {len(records)}")
    print(f"JSON errors: {len(json_errors)}")
    print(f"Duplicate sequence IDs: {len(duplicate_sequence_ids)}")
    print(f"Missing IDs: {len(missing_ids)}")
    print(f"Hard errors: {len(hard_errors)}")
    print(f"Warnings: {len(warnings)}")
    print(f"Report written to: {OUTPUT_PATH}")

    print("\n=== INTERVENTION COUNTS ===")
    print(dict(intervention_type_counts))

    print("\n=== ORIGINAL ISSUE TYPE COUNTS ===")
    print(dict(original_issue_type_counts))

    print("\n=== EXPECTED ISSUE TYPE COUNTS ===")
    print(dict(expected_issue_type_counts))

    print("\n=== INTERVENTION BY ORIGINAL ISSUE TYPE ===")
    for issue_type, counts in intervention_by_original_issue_type.items():
        print(issue_type, dict(counts))

    print("\n=== CHANGED FIELD COUNTS ===")
    print(dict(changed_field_counts))

    if hard_errors:
        print("\n=== FIRST 20 HARD ERRORS ===")
        for error in hard_errors[:20]:
            print(json.dumps(error, indent=2))

    if warnings:
        print("\n=== FIRST 20 WARNINGS ===")
        for warning in warnings[:20]:
            print(json.dumps(warning, indent=2))

    if report["passed"]:
        print("\n✅ PASSED: gold intervention dataset is structurally clean.")
        if warnings:
            print("⚠️  Passed with warnings. Review warnings if you want stronger publication quality.")
    else:
        print("\n❌ FAILED: fix hard errors before freezing gold intervention dataset.")


if __name__ == "__main__":
    main()