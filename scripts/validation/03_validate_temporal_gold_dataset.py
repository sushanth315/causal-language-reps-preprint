import json
from pathlib import Path
from collections import Counter, defaultdict

# -----------------------------
# CONFIG
# -----------------------------

INPUT_PATH = Path("data/processed/gold_temporal_dataset.jsonl")
OUTPUT_PATH = Path("outputs/validation/gold_temporal_validation_report.jsonl")

EXPECTED_RECORDS = 520

ALLOWED_ISSUE_TYPES = {
    "air_conditioning",
    "wifi",
    "housekeeping_towel",
    "billing_refund",
    "noise_security",
}

ALLOWED_FINAL_ISSUE_STATES = {
    "resolved",
    "partially_resolved",
    "unresolved",
    "pending",
}

ALLOWED_TEMPORAL_ISSUE_STATES = {
    "reported",
    "assigned",
    "in_progress",
    "partially_resolved",
    "resolved",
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
    "original_temporal_states",
    "intervened_temporal_states",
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

REQUIRED_TEMPORAL_STATE_FIELDS = REQUIRED_GT_FIELDS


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
                    "line_preview": line[:300],
                })

    return records, json_errors


def extract_numeric_id(sequence_id):
    if not isinstance(sequence_id, str):
        return None

    if not sequence_id.startswith("hotel_"):
        return None

    try:
        return int(sequence_id.replace("hotel_", ""))
    except Exception:
        return None


def validate_sequence_steps(sequence, sequence_id, field_name):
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
    actual_ts = [step.get("t") for step in sequence if isinstance(step, dict)]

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
                "type": f"{field_name}_empty_text",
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

    missing = REQUIRED_GT_FIELDS - set(gt.keys())
    extra = set(gt.keys()) - REQUIRED_GT_FIELDS

    if missing:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_missing_fields",
            "details": sorted(missing),
        })

    if extra:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_extra_fields",
            "details": sorted(extra),
        })

    if missing:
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

    if issue_state not in ALLOWED_FINAL_ISSUE_STATES:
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

    # Final label-combo rules
    if issue_state == "resolved" and resolution_delay == "delayed":
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_invalid_label_combo",
            "details": "resolved should not use delayed",
        })

    if issue_state == "partially_resolved" and guest_sentiment == "satisfied":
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


def states_equal_to_gt(state, gt):
    if not isinstance(state, dict) or not isinstance(gt, dict):
        return False

    for field in REQUIRED_GT_FIELDS:
        if state.get(field) != gt.get(field):
            return False

    return True


def validate_temporal_states(record, variant):
    errors = []
    warnings = []

    sequence_id = record.get("sequence_id", "UNKNOWN")

    if variant == "original":
        sequence = record.get("original_sequence")
        temporal_states = record.get("original_temporal_states")
        final_gt = record.get("original_ground_truth")
    elif variant == "intervened":
        sequence = record.get("intervened_sequence")
        temporal_states = record.get("intervened_temporal_states")
        final_gt = record.get("expected_ground_truth")
    else:
        raise ValueError(f"Unknown variant: {variant}")

    field_name = f"{variant}_temporal_states"

    if not isinstance(temporal_states, list):
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_not_list",
            "details": type(temporal_states).__name__,
        })
        return errors, warnings

    if not isinstance(sequence, list):
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{variant}_sequence_not_list_for_temporal_check",
            "details": type(sequence).__name__,
        })
        return errors, warnings

    if len(temporal_states) != len(sequence):
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_length_mismatch",
            "details": {
                "sequence_length": len(sequence),
                "temporal_states_length": len(temporal_states),
            },
        })

    expected_ts = list(range(1, len(temporal_states) + 1))
    actual_ts = []

    for item in temporal_states:
        if isinstance(item, dict):
            actual_ts.append(item.get("t"))

    if actual_ts != expected_ts:
        errors.append({
            "sequence_id": sequence_id,
            "type": f"{field_name}_non_continuous_t_values",
            "details": {
                "expected": expected_ts,
                "actual": actual_ts,
            },
        })

    previous_assigned_department = None
    previous_root_cause = None

    for idx, temporal_item in enumerate(temporal_states):
        t = idx + 1

        if not isinstance(temporal_item, dict):
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_item_not_object",
                "details": {"t_index": t},
            })
            continue

        if "t" not in temporal_item or "state" not in temporal_item:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_item_missing_t_or_state",
                "details": temporal_item,
            })
            continue

        state = temporal_item.get("state")
        if not isinstance(state, dict):
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_state_not_object",
                "details": {"t": t, "state_type": type(state).__name__},
            })
            continue

        missing = REQUIRED_TEMPORAL_STATE_FIELDS - set(state.keys())
        extra = set(state.keys()) - REQUIRED_TEMPORAL_STATE_FIELDS

        if missing:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_state_missing_fields",
                "details": {"t": t, "missing": sorted(missing)},
            })

        if extra:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_state_extra_fields",
                "details": {"t": t, "extra": sorted(extra)},
            })

        if missing:
            continue

        issue_type = state.get("issue_type")
        issue_state = state.get("issue_state")
        resolution_delay = state.get("resolution_delay")
        assigned_department = state.get("assigned_department")
        root_cause = state.get("root_cause")
        guest_sentiment = state.get("guest_sentiment")

        # Allowed values
        if issue_type not in ALLOWED_ISSUE_TYPES:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_issue_type",
                "details": {"t": t, "value": issue_type},
            })

        if issue_state not in ALLOWED_TEMPORAL_ISSUE_STATES:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_temporal_issue_state",
                "details": {"t": t, "value": issue_state},
            })

        if resolution_delay is not None and resolution_delay not in ALLOWED_RESOLUTION_DELAYS:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_resolution_delay",
                "details": {"t": t, "value": resolution_delay},
            })

        if assigned_department is not None and assigned_department not in ALLOWED_DEPARTMENTS:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_assigned_department",
                "details": {"t": t, "value": assigned_department},
            })

        if guest_sentiment not in ALLOWED_GUEST_SENTIMENTS:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_invalid_guest_sentiment",
                "details": {"t": t, "value": guest_sentiment},
            })

        # Room and issue_type must match final GT for that variant
        if isinstance(final_gt, dict):
            if state.get("room") != final_gt.get("room"):
                errors.append({
                    "sequence_id": sequence_id,
                    "type": f"{field_name}_room_mismatch_with_final_gt",
                    "details": {
                        "t": t,
                        "state_room": state.get("room"),
                        "final_room": final_gt.get("room"),
                    },
                })

            if state.get("issue_type") != final_gt.get("issue_type"):
                errors.append({
                    "sequence_id": sequence_id,
                    "type": f"{field_name}_issue_type_mismatch_with_final_gt",
                    "details": {
                        "t": t,
                        "state_issue_type": state.get("issue_type"),
                        "final_issue_type": final_gt.get("issue_type"),
                    },
                })

        # Department mapping, when assigned_department is not null
        expected_dept = EXPECTED_DEPARTMENT_BY_ISSUE.get(issue_type)
        if assigned_department is not None and expected_dept and assigned_department != expected_dept:
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_department_mismatch",
                "details": {
                    "t": t,
                    "issue_type": issue_type,
                    "assigned_department": assigned_department,
                    "expected_department": expected_dept,
                },
            })

        # resolution_delay should usually be null until outcome states
        if issue_state in {"reported", "assigned", "in_progress"} and resolution_delay is not None:
            warnings.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_early_resolution_delay_warning",
                "details": {
                    "t": t,
                    "issue_state": issue_state,
                    "resolution_delay": resolution_delay,
                },
            })

        # assigned_department should usually not disappear after it appears
        if assigned_department is not None:
            previous_assigned_department = assigned_department
        elif previous_assigned_department is not None:
            warnings.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_assigned_department_disappeared_warning",
                "details": {
                    "t": t,
                    "previous_assigned_department": previous_assigned_department,
                    "current_assigned_department": assigned_department,
                },
            })

        # root_cause should usually not disappear after it appears
        if root_cause is not None:
            previous_root_cause = root_cause
        elif previous_root_cause is not None:
            warnings.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_root_cause_disappeared_warning",
                "details": {
                    "t": t,
                    "previous_root_cause": previous_root_cause,
                    "current_root_cause": root_cause,
                },
            })

    # Final temporal state must exactly equal final ground truth
    if temporal_states:
        final_temporal_item = temporal_states[-1]
        final_state = final_temporal_item.get("state") if isinstance(final_temporal_item, dict) else None

        if not states_equal_to_gt(final_state, final_gt):
            errors.append({
                "sequence_id": sequence_id,
                "type": f"{field_name}_final_state_does_not_match_ground_truth",
                "details": {
                    "final_temporal_state": final_state,
                    "ground_truth": final_gt,
                },
            })

    return errors, warnings


def validate_record(record):
    errors = []
    warnings = []

    sequence_id = record.get("sequence_id", "UNKNOWN")

    missing_top = REQUIRED_TOP_LEVEL_FIELDS - set(record.keys())
    if missing_top:
        errors.append({
            "sequence_id": sequence_id,
            "type": "missing_top_level_fields",
            "details": sorted(missing_top),
        })
        return errors, warnings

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

    errors.extend(validate_sequence_steps(record.get("original_sequence"), sequence_id, "original_sequence"))
    errors.extend(validate_sequence_steps(record.get("intervened_sequence"), sequence_id, "intervened_sequence"))

    errors.extend(validate_ground_truth(record.get("original_ground_truth"), sequence_id, "original_ground_truth"))
    errors.extend(validate_ground_truth(record.get("expected_ground_truth"), sequence_id, "expected_ground_truth"))

    original_errors, original_warnings = validate_temporal_states(record, "original")
    intervened_errors, intervened_warnings = validate_temporal_states(record, "intervened")

    errors.extend(original_errors)
    errors.extend(intervened_errors)
    warnings.extend(original_warnings)
    warnings.extend(intervened_warnings)

    return errors, warnings


# -----------------------------
# MAIN
# -----------------------------

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    records, json_errors = load_jsonl(INPUT_PATH)

    all_errors = []
    all_warnings = []

    sequence_ids = []
    numeric_ids = []

    intervention_counts = Counter()
    original_issue_type_counts = Counter()
    expected_issue_type_counts = Counter()
    original_final_state_counts = Counter()
    expected_final_state_counts = Counter()
    temporal_state_counts = Counter()

    records_by_intervention_and_issue = defaultdict(Counter)

    for record in records:
        sequence_id = record.get("sequence_id", "UNKNOWN")
        sequence_ids.append(sequence_id)

        numeric_id = extract_numeric_id(sequence_id)
        if numeric_id is not None:
            numeric_ids.append(numeric_id)

        intervention_type = record.get("intervention_type")
        intervention_counts[intervention_type] += 1

        original_gt = record.get("original_ground_truth", {})
        expected_gt = record.get("expected_ground_truth", {})

        if isinstance(original_gt, dict):
            original_issue_type = original_gt.get("issue_type")
            original_issue_type_counts[original_issue_type] += 1
            original_final_state_counts[original_gt.get("issue_state")] += 1
            records_by_intervention_and_issue[original_issue_type][intervention_type] += 1

        if isinstance(expected_gt, dict):
            expected_issue_type_counts[expected_gt.get("issue_type")] += 1
            expected_final_state_counts[expected_gt.get("issue_state")] += 1

        for temporal_field in ["original_temporal_states", "intervened_temporal_states"]:
            temporal_states = record.get(temporal_field, [])
            if isinstance(temporal_states, list):
                for item in temporal_states:
                    if isinstance(item, dict) and isinstance(item.get("state"), dict):
                        temporal_state_counts[item["state"].get("issue_state")] += 1

        errors, warnings = validate_record(record)
        all_errors.extend(errors)
        all_warnings.extend(warnings)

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
    warning_type_counts = Counter(warning["type"] for warning in all_warnings)

    hard_errors = all_errors

    report = {
        "input_path": str(INPUT_PATH),
        "total_records": len(records),
        "expected_records": EXPECTED_RECORDS,
        "record_count_matches_expected": len(records) == EXPECTED_RECORDS,

        "json_parse_errors_count": len(json_errors),
        "json_parse_errors": json_errors,

        "duplicate_sequence_ids_count": len(duplicate_sequence_ids),
        "duplicate_sequence_ids": duplicate_sequence_ids,

        "id_min": min(numeric_ids) if numeric_ids else None,
        "id_max": max(numeric_ids) if numeric_ids else None,
        "missing_ids_count": len(missing_ids),
        "missing_ids": missing_ids,

        "counts": {
            "intervention_type": dict(intervention_counts),
            "original_issue_type": dict(original_issue_type_counts),
            "expected_issue_type": dict(expected_issue_type_counts),
            "original_final_issue_state": dict(original_final_state_counts),
            "expected_final_issue_state": dict(expected_final_state_counts),
            "temporal_issue_state": dict(temporal_state_counts),
            "intervention_by_original_issue_type": {
                issue_type: dict(counter)
                for issue_type, counter in records_by_intervention_and_issue.items()
            },
        },

        "hard_errors_count": len(hard_errors),
        "warnings_count": len(all_warnings),
        "error_type_counts": dict(error_type_counts),
        "warning_type_counts": dict(warning_type_counts),
        "hard_errors": hard_errors,
        "warnings": all_warnings,

        "passed": (
            len(records) == EXPECTED_RECORDS
            and len(json_errors) == 0
            and len(duplicate_sequence_ids) == 0
            and len(missing_ids) == 0
            and len(hard_errors) == 0
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== TEMPORAL GOLD DATASET VALIDATION ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Records: {len(records)} / expected {EXPECTED_RECORDS}")
    print(f"JSON errors: {len(json_errors)}")
    print(f"Duplicate sequence IDs: {len(duplicate_sequence_ids)}")
    print(f"Missing IDs: {len(missing_ids)}")
    print(f"Hard errors: {len(hard_errors)}")
    print(f"Warnings: {len(all_warnings)}")
    print(f"Report written to: {OUTPUT_PATH}")

    print("\n=== INTERVENTION COUNTS ===")
    print(dict(intervention_counts))

    print("\n=== ORIGINAL ISSUE TYPE COUNTS ===")
    print(dict(original_issue_type_counts))

    print("\n=== EXPECTED ISSUE TYPE COUNTS ===")
    print(dict(expected_issue_type_counts))

    print("\n=== TEMPORAL ISSUE STATE COUNTS ===")
    print(dict(temporal_state_counts))

    print("\n=== INTERVENTION BY ORIGINAL ISSUE TYPE ===")
    for issue_type, counts in records_by_intervention_and_issue.items():
        print(issue_type, dict(counts))

    if hard_errors:
        print("\n=== FIRST 25 HARD ERRORS ===")
        for error in hard_errors[:25]:
            print(json.dumps(error, indent=2))

    if all_warnings:
        print("\n=== FIRST 25 WARNINGS ===")
        for warning in all_warnings[:25]:
            print(json.dumps(warning, indent=2))

    if report["passed"]:
        print("\n✅ PASSED: temporal gold dataset is structurally clean.")
        if all_warnings:
            print("⚠️  Passed with warnings. Review warnings if you want stricter temporal quality.")
    else:
        print("\n❌ FAILED: fix hard errors before freezing temporal gold dataset.")


if __name__ == "__main__":
    main()