import json
from pathlib import Path
from collections import Counter

# -----------------------------
# CONFIG
# -----------------------------

INPUT_PATH = Path("data/processed/silver_temporal_dataset.jsonl")
OUTPUT_REPORT_PATH = Path("outputs/validation/silver_temporal_validation_report.json")

EXPECTED_RECORDS = 520

ALLOWED_INTERVENTION_TYPES = {
    "issue_type_change",
    "state_change",
    "event_removal",
    "temporal_reorder",
}

ALLOWED_ISSUE_TYPES = {
    "air_conditioning",
    "wifi",
    "housekeeping_towel",
    "billing_refund",
    "noise_security",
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

ALLOWED_FINAL_ISSUE_STATES = {
    "resolved",
    "partially_resolved",
    "unresolved",
    "pending",
}

ALLOWED_RESOLUTION_DELAYS = {
    "on_time",
    "late",
    "delayed",
    None,
}

ALLOWED_FINAL_RESOLUTION_DELAYS = {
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
    None,
}

ALLOWED_FINAL_DEPARTMENTS = {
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

REQUIRED_TOP_LEVEL_FIELDS = {
    "sequence_id",
    "intervention_id",
    "intervention_type",
    "original_sequence",
    "intervened_sequence",
    "silver_original_ground_truth",
    "silver_expected_ground_truth",
    "silver_original_temporal_states",
    "silver_intervened_temporal_states",
}

REQUIRED_STATE_FIELDS = {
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
    rows = []
    json_errors = []

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                json_errors.append({
                    "line_number": line_number,
                    "error": str(e),
                    "line_preview": line[:250],
                })

    return rows, json_errors


def validate_sequence(sequence, sequence_id, intervention_id, field_name):
    errors = []

    if not isinstance(sequence, list):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{field_name}_not_list",
            "details": type(sequence).__name__,
        })
        return errors

    if not (5 <= len(sequence) <= 7):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{field_name}_invalid_length",
            "details": len(sequence),
        })

    expected_ts = list(range(1, len(sequence) + 1))
    actual_ts = []

    for item in sequence:
        if isinstance(item, dict):
            actual_ts.append(item.get("t"))

    if actual_ts != expected_ts:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{field_name}_non_continuous_t_values",
            "details": {
                "expected": expected_ts,
                "actual": actual_ts,
            },
        })

    for idx, event in enumerate(sequence, start=1):
        if not isinstance(event, dict):
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{field_name}_event_not_object",
                "details": {"index": idx},
            })
            continue

        if "t" not in event or "text" not in event:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{field_name}_event_missing_t_or_text",
                "details": event,
            })

        text = event.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{field_name}_empty_event_text",
                "details": {"index": idx},
            })

    return errors


def validate_state_schema(state, sequence_id, intervention_id, context, is_final=False):
    """
    Hard validation only.

    For SILVER data, we do NOT hard-fail suspicious label combinations like:
    - pending + neutral
    - resolved + delayed
    - partially_resolved + satisfied

    Those are quality issues and should remain warnings because silver is allowed to be noisy.
    """
    errors = []

    if not isinstance(state, dict):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{context}_state_not_object",
            "details": type(state).__name__,
        })
        return errors

    missing = REQUIRED_STATE_FIELDS - set(state.keys())
    extra = set(state.keys()) - REQUIRED_STATE_FIELDS

    if missing:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{context}_state_missing_fields",
            "details": sorted(missing),
        })

    if extra:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{context}_state_extra_fields",
            "details": sorted(extra),
        })

    room = state.get("room")
    issue_type = state.get("issue_type")
    issue_state = state.get("issue_state")
    resolution_delay = state.get("resolution_delay")
    assigned_department = state.get("assigned_department")
    root_cause = state.get("root_cause")
    guest_sentiment = state.get("guest_sentiment")

    if not isinstance(room, str) or not room.strip():
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{context}_invalid_room",
            "details": room,
        })

    if issue_type not in ALLOWED_ISSUE_TYPES:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{context}_invalid_issue_type",
            "details": issue_type,
        })

    if is_final:
        if issue_state not in ALLOWED_FINAL_ISSUE_STATES:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_final_issue_state",
                "details": issue_state,
            })

        if resolution_delay not in ALLOWED_FINAL_RESOLUTION_DELAYS:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_final_resolution_delay",
                "details": resolution_delay,
            })

        if assigned_department not in ALLOWED_FINAL_DEPARTMENTS:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_final_assigned_department",
                "details": assigned_department,
            })

        if not isinstance(root_cause, str) or not root_cause.strip():
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_final_root_cause",
                "details": root_cause,
            })

    else:
        if issue_state not in ALLOWED_TEMPORAL_ISSUE_STATES:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_temporal_issue_state",
                "details": issue_state,
            })

        if resolution_delay not in ALLOWED_RESOLUTION_DELAYS:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_resolution_delay",
                "details": resolution_delay,
            })

        if assigned_department not in ALLOWED_DEPARTMENTS:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_assigned_department",
                "details": assigned_department,
            })

        if root_cause is not None and not isinstance(root_cause, str):
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_invalid_root_cause",
                "details": root_cause,
            })

    if guest_sentiment not in ALLOWED_GUEST_SENTIMENTS:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{context}_invalid_guest_sentiment",
            "details": guest_sentiment,
        })

    return errors


def silver_quality_warnings_for_state(
    state,
    sequence_id,
    intervention_id,
    context,
    variant=None,
    t=None,
    is_final=False,
):
    """
    Silver-specific quality warnings.

    These are not hard errors because silver labels are allowed to be noisy.
    We keep them so later analysis can report silver quality problems.
    """
    warnings = []

    if not isinstance(state, dict):
        return warnings

    issue_state = state.get("issue_state")
    resolution_delay = state.get("resolution_delay")
    assigned_department = state.get("assigned_department")
    root_cause = state.get("root_cause")
    guest_sentiment = state.get("guest_sentiment")

    base = {
        "sequence_id": sequence_id,
        "intervention_id": intervention_id,
        "context": context,
    }

    if variant is not None:
        base["variant"] = variant

    if t is not None:
        base["t"] = t

    # Final silver label-combo warnings.
    if is_final:
        if issue_state == "resolved" and resolution_delay == "delayed":
            warnings.append({
                **base,
                "type": "silver_final_resolved_with_delayed",
                "details": "Silver final state has resolved + delayed.",
            })

        if issue_state == "partially_resolved" and guest_sentiment == "satisfied":
            warnings.append({
                **base,
                "type": "silver_final_partially_resolved_with_satisfied",
                "details": "Silver final state has partially_resolved + satisfied.",
            })

        if issue_state == "unresolved":
            if resolution_delay != "delayed":
                warnings.append({
                    **base,
                    "type": "silver_final_unresolved_without_delayed",
                    "details": "Silver final unresolved state does not use delayed.",
                })

            if guest_sentiment != "dissatisfied":
                warnings.append({
                    **base,
                    "type": "silver_final_unresolved_without_dissatisfied",
                    "details": "Silver final unresolved state does not use dissatisfied sentiment.",
                })

        if issue_state == "pending":
            if resolution_delay != "delayed":
                warnings.append({
                    **base,
                    "type": "silver_final_pending_without_delayed",
                    "details": "Silver final pending state does not use delayed.",
                })

            if guest_sentiment != "dissatisfied":
                warnings.append({
                    **base,
                    "type": "silver_final_pending_without_dissatisfied",
                    "details": "Silver final pending state does not use dissatisfied sentiment.",
                })

    # Intermediate silver quality warnings.
    else:
        if issue_state == "assigned" and assigned_department is None:
            warnings.append({
                **base,
                "type": "assigned_state_with_null_department",
                "details": "State is assigned but assigned_department is null.",
            })

        if issue_state in {"resolved", "partially_resolved"} and resolution_delay is None:
            warnings.append({
                **base,
                "type": "resolved_like_state_with_null_delay",
                "details": "Resolved/partially_resolved state usually should have delay set.",
            })

        if issue_state == "in_progress" and root_cause is not None and t is not None and t <= 2:
            warnings.append({
                **base,
                "type": "early_root_cause",
                "details": "Root cause appears very early.",
            })

        if issue_state == "resolved" and resolution_delay == "delayed":
            warnings.append({
                **base,
                "type": "silver_intermediate_resolved_with_delayed",
                "details": "Intermediate silver state has resolved + delayed.",
            })

        if issue_state == "partially_resolved" and guest_sentiment == "satisfied":
            warnings.append({
                **base,
                "type": "silver_intermediate_partially_resolved_with_satisfied",
                "details": "Intermediate silver state has partially_resolved + satisfied.",
            })

    return warnings


def validate_temporal_states(row, variant):
    errors = []
    warnings = []

    sequence_id = row.get("sequence_id", "UNKNOWN")
    intervention_id = row.get("intervention_id", "UNKNOWN")

    if variant == "original":
        sequence = row.get("original_sequence")
        temporal_states = row.get("silver_original_temporal_states")
        final_gt = row.get("silver_original_ground_truth")
        state_field_name = "silver_original_temporal_states"
        gt_field_name = "silver_original_ground_truth"
    elif variant == "intervened":
        sequence = row.get("intervened_sequence")
        temporal_states = row.get("silver_intervened_temporal_states")
        final_gt = row.get("silver_expected_ground_truth")
        state_field_name = "silver_intervened_temporal_states"
        gt_field_name = "silver_expected_ground_truth"
    else:
        raise ValueError(f"Invalid variant: {variant}")

    if not isinstance(sequence, list):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{variant}_sequence_not_list",
            "details": type(sequence).__name__,
        })
        return errors, warnings

    if not isinstance(temporal_states, list):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{state_field_name}_not_list",
            "details": type(temporal_states).__name__,
        })
        return errors, warnings

    if not isinstance(final_gt, dict):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{gt_field_name}_not_object",
            "details": type(final_gt).__name__,
        })
        return errors, warnings

    if len(sequence) != len(temporal_states):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": f"{state_field_name}_length_mismatch",
            "details": {
                "sequence_length": len(sequence),
                "temporal_state_length": len(temporal_states),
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
            "intervention_id": intervention_id,
            "type": f"{state_field_name}_non_continuous_t_values",
            "details": {
                "expected": expected_ts,
                "actual": actual_ts,
            },
        })

    for idx, item in enumerate(temporal_states, start=1):
        context = f"{variant}_t{idx}"

        if not isinstance(item, dict):
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_temporal_item_not_object",
                "details": type(item).__name__,
            })
            continue

        if "t" not in item or "state" not in item:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_temporal_item_missing_t_or_state",
                "details": item,
            })
            continue

        if item.get("t") != idx:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{context}_t_mismatch",
                "details": {
                    "expected": idx,
                    "actual": item.get("t"),
                },
            })

        state = item.get("state")
        is_final = idx == len(temporal_states)

        errors.extend(validate_state_schema(
            state=state,
            sequence_id=sequence_id,
            intervention_id=intervention_id,
            context=context,
            is_final=is_final,
        ))

        warnings.extend(silver_quality_warnings_for_state(
            state=state,
            sequence_id=sequence_id,
            intervention_id=intervention_id,
            context=context,
            variant=variant,
            t=idx,
            is_final=is_final,
        ))

    # Hard rule:
    # final temporal state must exactly match silver final GT.
    # This is internal silver consistency, not gold leakage.
    if temporal_states and isinstance(temporal_states[-1], dict):
        final_temporal_state = temporal_states[-1].get("state")
        if final_temporal_state != final_gt:
            errors.append({
                "sequence_id": sequence_id,
                "intervention_id": intervention_id,
                "type": f"{state_field_name}_final_state_mismatch",
                "details": {
                    "final_temporal_state": final_temporal_state,
                    "silver_final_ground_truth": final_gt,
                },
            })

    return errors, warnings


def validate_record(row):
    errors = []
    warnings = []

    sequence_id = row.get("sequence_id", "UNKNOWN")
    intervention_id = row.get("intervention_id", "UNKNOWN")

    missing = REQUIRED_TOP_LEVEL_FIELDS - set(row.keys())
    extra = set(row.keys()) - REQUIRED_TOP_LEVEL_FIELDS

    if missing:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": "missing_top_level_fields",
            "details": sorted(missing),
        })
        return errors, warnings

    if extra:
        warnings.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": "extra_top_level_fields",
            "details": sorted(extra),
        })

    if not isinstance(sequence_id, str) or not sequence_id.startswith("hotel_"):
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": "invalid_sequence_id",
            "details": sequence_id,
        })

    if not isinstance(intervention_id, str) or not intervention_id.strip():
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": "invalid_intervention_id",
            "details": intervention_id,
        })

    if row.get("intervention_type") not in ALLOWED_INTERVENTION_TYPES:
        errors.append({
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "type": "invalid_intervention_type",
            "details": row.get("intervention_type"),
        })

    errors.extend(validate_sequence(
        sequence=row.get("original_sequence"),
        sequence_id=sequence_id,
        intervention_id=intervention_id,
        field_name="original_sequence",
    ))

    errors.extend(validate_sequence(
        sequence=row.get("intervened_sequence"),
        sequence_id=sequence_id,
        intervention_id=intervention_id,
        field_name="intervened_sequence",
    ))

    # Silver final GT schema validation.
    # Suspicious label combos become warnings, not hard errors.
    silver_original_gt = row.get("silver_original_ground_truth")
    silver_expected_gt = row.get("silver_expected_ground_truth")

    errors.extend(validate_state_schema(
        state=silver_original_gt,
        sequence_id=sequence_id,
        intervention_id=intervention_id,
        context="silver_original_ground_truth",
        is_final=True,
    ))

    errors.extend(validate_state_schema(
        state=silver_expected_gt,
        sequence_id=sequence_id,
        intervention_id=intervention_id,
        context="silver_expected_ground_truth",
        is_final=True,
    ))

    warnings.extend(silver_quality_warnings_for_state(
        state=silver_original_gt,
        sequence_id=sequence_id,
        intervention_id=intervention_id,
        context="silver_original_ground_truth",
        is_final=True,
    ))

    warnings.extend(silver_quality_warnings_for_state(
        state=silver_expected_gt,
        sequence_id=sequence_id,
        intervention_id=intervention_id,
        context="silver_expected_ground_truth",
        is_final=True,
    ))

    original_errors, original_warnings = validate_temporal_states(row, "original")
    intervened_errors, intervened_warnings = validate_temporal_states(row, "intervened")

    errors.extend(original_errors)
    errors.extend(intervened_errors)
    warnings.extend(original_warnings)
    warnings.extend(intervened_warnings)

    return errors, warnings


# -----------------------------
# MAIN
# -----------------------------

def main():
    rows, json_errors = load_jsonl(INPUT_PATH)

    all_errors = []
    all_warnings = []

    sequence_ids = []
    intervention_ids = []

    intervention_type_counts = Counter()
    silver_original_issue_type_counts = Counter()
    silver_expected_issue_type_counts = Counter()
    temporal_issue_state_counts = Counter()

    original_temporal_rows = 0
    intervened_temporal_rows = 0

    for row in rows:
        sequence_id = row.get("sequence_id")
        intervention_id = row.get("intervention_id")

        sequence_ids.append(sequence_id)
        intervention_ids.append(intervention_id)

        intervention_type_counts[row.get("intervention_type")] += 1

        original_gt = row.get("silver_original_ground_truth", {})
        expected_gt = row.get("silver_expected_ground_truth", {})

        if isinstance(original_gt, dict):
            silver_original_issue_type_counts[original_gt.get("issue_type")] += 1

        if isinstance(expected_gt, dict):
            silver_expected_issue_type_counts[expected_gt.get("issue_type")] += 1

        for state_list_name in [
            "silver_original_temporal_states",
            "silver_intervened_temporal_states",
        ]:
            state_list = row.get(state_list_name, [])

            if isinstance(state_list, list):
                if state_list_name == "silver_original_temporal_states":
                    original_temporal_rows += len(state_list)
                else:
                    intervened_temporal_rows += len(state_list)

                for item in state_list:
                    if isinstance(item, dict) and isinstance(item.get("state"), dict):
                        temporal_issue_state_counts[item["state"].get("issue_state")] += 1

        errors, warnings = validate_record(row)
        all_errors.extend(errors)
        all_warnings.extend(warnings)

    duplicate_sequence_ids = sorted([
        sid for sid, count in Counter(sequence_ids).items()
        if sid is not None and count > 1
    ])

    duplicate_intervention_ids = sorted([
        iid for iid, count in Counter(intervention_ids).items()
        if iid is not None and count > 1
    ])

    for sid in duplicate_sequence_ids:
        all_errors.append({
            "sequence_id": sid,
            "type": "duplicate_sequence_id",
            "details": sid,
        })

    for iid in duplicate_intervention_ids:
        all_errors.append({
            "intervention_id": iid,
            "type": "duplicate_intervention_id",
            "details": iid,
        })

    error_type_counts = Counter(error["type"] for error in all_errors)
    warning_type_counts = Counter(warning["type"] for warning in all_warnings)

    report = {
        "input_path": str(INPUT_PATH),
        "expected_records": EXPECTED_RECORDS,
        "records": len(rows),

        "json_errors_count": len(json_errors),
        "json_errors": json_errors,

        "duplicate_sequence_ids_count": len(duplicate_sequence_ids),
        "duplicate_sequence_ids": duplicate_sequence_ids,

        "duplicate_intervention_ids_count": len(duplicate_intervention_ids),
        "duplicate_intervention_ids": duplicate_intervention_ids,

        "hard_errors_count": len(all_errors),
        "warnings_count": len(all_warnings),

        "hard_error_type_counts": dict(error_type_counts),
        "warning_type_counts": dict(warning_type_counts),

        "counts": {
            "intervention_type": dict(intervention_type_counts),
            "silver_original_issue_type": dict(silver_original_issue_type_counts),
            "silver_expected_issue_type": dict(silver_expected_issue_type_counts),
            "temporal_issue_state": dict(temporal_issue_state_counts),
            "original_temporal_state_rows": original_temporal_rows,
            "intervened_temporal_state_rows": intervened_temporal_rows,
            "total_temporal_state_rows": original_temporal_rows + intervened_temporal_rows,
        },

        "hard_errors": all_errors,
        "warnings": all_warnings,

        "passed": (
            len(rows) == EXPECTED_RECORDS
            and len(json_errors) == 0
            and len(duplicate_sequence_ids) == 0
            and len(duplicate_intervention_ids) == 0
            and len(all_errors) == 0
        ),
    }

    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== SILVER TEMPORAL DATASET VALIDATION ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Records: {len(rows)} / expected {EXPECTED_RECORDS}")
    print(f"JSON errors: {len(json_errors)}")
    print(f"Duplicate sequence IDs: {len(duplicate_sequence_ids)}")
    print(f"Duplicate intervention IDs: {len(duplicate_intervention_ids)}")
    print(f"Hard errors: {len(all_errors)}")
    print(f"Warnings: {len(all_warnings)}")
    print(f"Report written to: {OUTPUT_REPORT_PATH}")

    print("\n=== COUNTS ===")
    print("intervention_type:", dict(intervention_type_counts))
    print("silver_original_issue_type:", dict(silver_original_issue_type_counts))
    print("silver_expected_issue_type:", dict(silver_expected_issue_type_counts))
    print("temporal_issue_state:", dict(temporal_issue_state_counts))
    print("original_temporal_state_rows:", original_temporal_rows)
    print("intervened_temporal_state_rows:", intervened_temporal_rows)
    print("total_temporal_state_rows:", original_temporal_rows + intervened_temporal_rows)

    if all_errors:
        print("\n=== FIRST 25 HARD ERRORS ===")
        for error in all_errors[:25]:
            print(json.dumps(error, indent=2))

    if all_warnings:
        print("\n=== FIRST 25 WARNINGS ===")
        for warning in all_warnings[:25]:
            print(json.dumps(warning, indent=2))

    if report["passed"]:
        print("\n✅ PASSED: silver temporal dataset is structurally clean.")
        if all_warnings:
            print("⚠️ Passed with warnings. These warnings are silver quality issues, not blockers.")
    else:
        print("\n❌ FAILED: fix hard errors before building silver temporal prefixes.")


if __name__ == "__main__":
    main()