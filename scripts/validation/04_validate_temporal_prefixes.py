import json
from pathlib import Path
from collections import Counter, defaultdict

# -----------------------------
# CONFIG
# -----------------------------

INPUT_PATH = Path("data/processed/temporal_prefixes.jsonl")
BUILD_REPORT_PATH = Path("outputs/validation/temporal_prefixes_build_report.json")
OUTPUT_REPORT_PATH = Path("outputs/validation/temporal_prefixes_validation_report.json")

ALLOWED_VARIANTS = {"original", "intervened"}

ALLOWED_INTERVENTION_TYPES = {
    "issue_type_change",
    "state_change",
    "event_removal",
    "temporal_reorder",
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

ALLOWED_ISSUE_TYPES = {
    "air_conditioning",
    "wifi",
    "housekeeping_towel",
    "billing_refund",
    "noise_security",
}

ALLOWED_RESOLUTION_DELAYS = {
    "on_time",
    "late",
    "delayed",
    None,
}

ALLOWED_DEPARTMENTS = {
    "maintenance",
    "it_support",
    "housekeeping",
    "billing",
    "security",
    None,
}

ALLOWED_GUEST_SENTIMENTS = {
    "satisfied",
    "neutral",
    "dissatisfied",
}

REQUIRED_TOP_LEVEL_FIELDS = {
    "prefix_id",
    "sequence_id",
    "intervention_id",
    "intervention_type",
    "variant",
    "t",
    "num_events_in_prefix",
    "total_events",
    "prefix_text",
    "temporal_state",
    "final_ground_truth",
    "direct_target_variables",
    "expected_downstream_variables",
    "should_remain_constant",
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

REQUIRED_FINAL_GT_FIELDS = REQUIRED_STATE_FIELDS


# -----------------------------
# HELPERS
# -----------------------------

def load_jsonl(path: Path):
    records = []
    json_errors = []

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
                records.append(row)
            except json.JSONDecodeError as e:
                json_errors.append({
                    "line_number": line_number,
                    "error": str(e),
                    "line_preview": line[:250],
                })

    return records, json_errors


def load_json(path: Path):
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_state_dict(row, state, field_name):
    errors = []

    prefix_id = row.get("prefix_id", "UNKNOWN")

    if not isinstance(state, dict):
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_not_object",
            "details": type(state).__name__,
        })
        return errors

    missing = REQUIRED_STATE_FIELDS - set(state.keys())
    extra = set(state.keys()) - REQUIRED_STATE_FIELDS

    if missing:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_missing_fields",
            "details": sorted(missing),
        })

    if extra:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_extra_fields",
            "details": sorted(extra),
        })

    issue_type = state.get("issue_type")
    issue_state = state.get("issue_state")
    resolution_delay = state.get("resolution_delay")
    assigned_department = state.get("assigned_department")
    guest_sentiment = state.get("guest_sentiment")
    room = state.get("room")

    if not isinstance(room, str) or not room.strip():
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_invalid_room",
            "details": room,
        })

    if issue_type not in ALLOWED_ISSUE_TYPES:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_invalid_issue_type",
            "details": issue_type,
        })

    if issue_state not in ALLOWED_TEMPORAL_ISSUE_STATES:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_invalid_issue_state",
            "details": issue_state,
        })

    if resolution_delay not in ALLOWED_RESOLUTION_DELAYS:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_invalid_resolution_delay",
            "details": resolution_delay,
        })

    if assigned_department not in ALLOWED_DEPARTMENTS:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_invalid_assigned_department",
            "details": assigned_department,
        })

    if guest_sentiment not in ALLOWED_GUEST_SENTIMENTS:
        errors.append({
            "prefix_id": prefix_id,
            "type": f"{field_name}_invalid_guest_sentiment",
            "details": guest_sentiment,
        })

    return errors


def validate_final_ground_truth(row, gt):
    errors = []

    prefix_id = row.get("prefix_id", "UNKNOWN")

    if not isinstance(gt, dict):
        errors.append({
            "prefix_id": prefix_id,
            "type": "final_ground_truth_not_object",
            "details": type(gt).__name__,
        })
        return errors

    missing = REQUIRED_FINAL_GT_FIELDS - set(gt.keys())
    extra = set(gt.keys()) - REQUIRED_FINAL_GT_FIELDS

    if missing:
        errors.append({
            "prefix_id": prefix_id,
            "type": "final_ground_truth_missing_fields",
            "details": sorted(missing),
        })

    if extra:
        errors.append({
            "prefix_id": prefix_id,
            "type": "final_ground_truth_extra_fields",
            "details": sorted(extra),
        })

    issue_state = gt.get("issue_state")

    if issue_state not in ALLOWED_FINAL_ISSUE_STATES:
        errors.append({
            "prefix_id": prefix_id,
            "type": "final_ground_truth_invalid_final_issue_state",
            "details": issue_state,
        })

    # Reuse temporal state validation for shared allowed values.
    errors.extend(validate_state_dict(row, gt, "final_ground_truth"))

    return errors


def validate_label_combo(row, state, field_name):
    errors = []
    prefix_id = row.get("prefix_id", "UNKNOWN")

    issue_state = state.get("issue_state")
    resolution_delay = state.get("resolution_delay")
    guest_sentiment = state.get("guest_sentiment")

    is_final_timestep = row.get("t") == row.get("total_events")

    # For intermediate temporal states, allow unresolved/pending with null delay/sentiment.
    # Strict final label rules only apply at the final timestep.
    if not is_final_timestep:
        if issue_state == "resolved" and resolution_delay == "delayed":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "resolved should not use delayed",
            })

        if issue_state == "partially_resolved" and guest_sentiment == "satisfied":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "partially_resolved should not have satisfied sentiment",
            })

        return errors

    # Strict rules for final timestep only.
    if issue_state == "resolved":
        if resolution_delay == "delayed":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "final resolved state should not use delayed",
            })

    if issue_state == "partially_resolved":
        if guest_sentiment == "satisfied":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "final partially_resolved should not have satisfied sentiment",
            })

    if issue_state == "unresolved":
        if resolution_delay != "delayed":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "final unresolved must use delayed",
            })
        if guest_sentiment != "dissatisfied":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "final unresolved must have dissatisfied sentiment",
            })

    if issue_state == "pending":
        if resolution_delay != "delayed":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "final pending must use delayed",
            })
        if guest_sentiment != "dissatisfied":
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{field_name}_invalid_label_combo",
                "details": "final pending must have dissatisfied sentiment",
            })

    return errors


def validate_prefix_text(row):
    errors = []
    prefix_id = row.get("prefix_id", "UNKNOWN")
    prefix_text = row.get("prefix_text")
    t = row.get("t")

    if not isinstance(prefix_text, str) or not prefix_text.strip():
        errors.append({
            "prefix_id": prefix_id,
            "type": "empty_prefix_text",
            "details": prefix_text,
        })
        return errors

    # Since build script formats each event as "t=<n>: ..."
    expected_markers = [f"t={i}:" for i in range(1, t + 1) if isinstance(t, int)]

    missing_markers = [
        marker for marker in expected_markers
        if marker not in prefix_text
    ]

    if missing_markers:
        errors.append({
            "prefix_id": prefix_id,
            "type": "prefix_text_missing_t_markers",
            "details": missing_markers,
        })

    return errors


def validate_row(row):
    errors = []

    prefix_id = row.get("prefix_id", "UNKNOWN")

    missing_top = REQUIRED_TOP_LEVEL_FIELDS - set(row.keys())
    extra_top = set(row.keys()) - REQUIRED_TOP_LEVEL_FIELDS

    if missing_top:
        errors.append({
            "prefix_id": prefix_id,
            "type": "missing_top_level_fields",
            "details": sorted(missing_top),
        })
        return errors

    if extra_top:
        errors.append({
            "prefix_id": prefix_id,
            "type": "extra_top_level_fields",
            "details": sorted(extra_top),
        })

    if not isinstance(row.get("prefix_id"), str) or not row.get("prefix_id").strip():
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_prefix_id",
            "details": row.get("prefix_id"),
        })

    if not isinstance(row.get("sequence_id"), str) or not row.get("sequence_id").startswith("hotel_"):
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_sequence_id",
            "details": row.get("sequence_id"),
        })

    if not isinstance(row.get("intervention_id"), str) or not row.get("intervention_id").strip():
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_intervention_id",
            "details": row.get("intervention_id"),
        })

    if row.get("intervention_type") not in ALLOWED_INTERVENTION_TYPES:
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_intervention_type",
            "details": row.get("intervention_type"),
        })

    if row.get("variant") not in ALLOWED_VARIANTS:
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_variant",
            "details": row.get("variant"),
        })

    t = row.get("t")
    total_events = row.get("total_events")
    num_events_in_prefix = row.get("num_events_in_prefix")

    if not isinstance(t, int) or t < 1:
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_t",
            "details": t,
        })

    if not isinstance(total_events, int) or total_events < 1:
        errors.append({
            "prefix_id": prefix_id,
            "type": "invalid_total_events",
            "details": total_events,
        })

    if isinstance(t, int) and isinstance(total_events, int):
        if t > total_events:
            errors.append({
                "prefix_id": prefix_id,
                "type": "t_greater_than_total_events",
                "details": {
                    "t": t,
                    "total_events": total_events,
                },
            })

    if num_events_in_prefix != t:
        errors.append({
            "prefix_id": prefix_id,
            "type": "num_events_in_prefix_mismatch",
            "details": {
                "num_events_in_prefix": num_events_in_prefix,
                "t": t,
            },
        })

    for list_field in [
        "direct_target_variables",
        "expected_downstream_variables",
        "should_remain_constant",
    ]:
        if not isinstance(row.get(list_field), list):
            errors.append({
                "prefix_id": prefix_id,
                "type": f"{list_field}_not_list",
                "details": row.get(list_field),
            })

    temporal_state = row.get("temporal_state")
    final_ground_truth = row.get("final_ground_truth")

    errors.extend(validate_state_dict(row, temporal_state, "temporal_state"))
    errors.extend(validate_final_ground_truth(row, final_ground_truth))

    if isinstance(temporal_state, dict):
        errors.extend(validate_label_combo(row, temporal_state, "temporal_state"))

    if isinstance(final_ground_truth, dict):
        errors.extend(validate_label_combo(row, final_ground_truth, "final_ground_truth"))

    errors.extend(validate_prefix_text(row))

    return errors


def states_match_final(row):
    """
    Final prefix row must have temporal_state == final_ground_truth.
    """
    if row.get("t") != row.get("total_events"):
        return True

    return row.get("temporal_state") == row.get("final_ground_truth")


# -----------------------------
# MAIN
# -----------------------------

def main():
    records, json_errors = load_jsonl(INPUT_PATH)
    build_report = load_json(BUILD_REPORT_PATH)

    all_errors = []

    prefix_ids = []
    group_to_ts = defaultdict(list)
    group_to_rows = defaultdict(list)

    variant_counts = Counter()
    intervention_type_counts = Counter()
    temporal_issue_state_counts = Counter()
    final_issue_state_counts = Counter()
    prefix_rows_by_intervention_id = Counter()

    for row in records:
        prefix_id = row.get("prefix_id", "UNKNOWN")
        prefix_ids.append(prefix_id)

        group_key = (
            row.get("intervention_id"),
            row.get("variant"),
        )

        group_to_ts[group_key].append(row.get("t"))
        group_to_rows[group_key].append(row)

        intervention_id = row.get("intervention_id")
        prefix_rows_by_intervention_id[intervention_id] += 1

        variant_counts[row.get("variant")] += 1
        intervention_type_counts[row.get("intervention_type")] += 1

        temporal_state = row.get("temporal_state", {})
        if isinstance(temporal_state, dict):
            temporal_issue_state_counts[temporal_state.get("issue_state")] += 1

        final_gt = row.get("final_ground_truth", {})
        if isinstance(final_gt, dict):
            final_issue_state_counts[final_gt.get("issue_state")] += 1

        all_errors.extend(validate_row(row))

        if not states_match_final(row):
            all_errors.append({
                "prefix_id": prefix_id,
                "type": "final_prefix_state_does_not_match_final_ground_truth",
                "details": {
                    "t": row.get("t"),
                    "total_events": row.get("total_events"),
                    "temporal_state": row.get("temporal_state"),
                    "final_ground_truth": row.get("final_ground_truth"),
                },
            })

    duplicate_prefix_ids = sorted([
        pid for pid, count in Counter(prefix_ids).items()
        if count > 1
    ])

    for pid in duplicate_prefix_ids:
        all_errors.append({
            "prefix_id": pid,
            "type": "duplicate_prefix_id",
            "details": pid,
        })

    # Check each intervention_id has both variants and continuous t values.
    intervention_to_variants = defaultdict(set)

    for (intervention_id, variant), ts in group_to_ts.items():
        intervention_to_variants[intervention_id].add(variant)

        clean_ts = sorted(t for t in ts if isinstance(t, int))

        if clean_ts:
            expected_ts = list(range(1, max(clean_ts) + 1))

            if clean_ts != expected_ts:
                all_errors.append({
                    "prefix_id": f"{intervention_id}_{variant}",
                    "type": "non_continuous_t_values_for_group",
                    "details": {
                        "intervention_id": intervention_id,
                        "variant": variant,
                        "expected": expected_ts,
                        "actual": clean_ts,
                    },
                })

    for intervention_id, variants in intervention_to_variants.items():
        if variants != ALLOWED_VARIANTS:
            all_errors.append({
                "prefix_id": intervention_id,
                "type": "missing_variant_for_intervention",
                "details": {
                    "intervention_id": intervention_id,
                    "variants_found": sorted(variants),
                    "expected": sorted(ALLOWED_VARIANTS),
                },
            })

    # Compare with build report if present.
    build_report_checks = {}

    if build_report:
        expected_num_prefix_rows = build_report.get("num_prefix_rows")
        expected_variant_counts = build_report.get("variant_counts", {})

        build_report_checks["expected_num_prefix_rows"] = expected_num_prefix_rows
        build_report_checks["actual_num_prefix_rows"] = len(records)
        build_report_checks["num_prefix_rows_match"] = (
            expected_num_prefix_rows == len(records)
        )

        build_report_checks["expected_variant_counts"] = expected_variant_counts
        build_report_checks["actual_variant_counts"] = dict(variant_counts)
        build_report_checks["variant_counts_match"] = (
            expected_variant_counts == dict(variant_counts)
        )

        if expected_num_prefix_rows is not None and expected_num_prefix_rows != len(records):
            all_errors.append({
                "prefix_id": "GLOBAL",
                "type": "build_report_num_prefix_rows_mismatch",
                "details": {
                    "expected_from_build_report": expected_num_prefix_rows,
                    "actual": len(records),
                },
            })

        if expected_variant_counts and expected_variant_counts != dict(variant_counts):
            all_errors.append({
                "prefix_id": "GLOBAL",
                "type": "build_report_variant_counts_mismatch",
                "details": {
                    "expected_from_build_report": expected_variant_counts,
                    "actual": dict(variant_counts),
                },
            })

    error_type_counts = Counter(error["type"] for error in all_errors)

    report = {
        "input_path": str(INPUT_PATH),
        "build_report_path": str(BUILD_REPORT_PATH),
        "total_prefix_rows": len(records),
        "json_parse_errors_count": len(json_errors),
        "json_parse_errors": json_errors,
        "duplicate_prefix_ids_count": len(duplicate_prefix_ids),
        "duplicate_prefix_ids": duplicate_prefix_ids,
        "counts": {
            "variant": dict(variant_counts),
            "intervention_type_over_prefix_rows": dict(intervention_type_counts),
            "temporal_issue_state": dict(temporal_issue_state_counts),
            "final_issue_state": dict(final_issue_state_counts),
            "prefix_rows_by_intervention_id_min": min(prefix_rows_by_intervention_id.values()) if prefix_rows_by_intervention_id else None,
            "prefix_rows_by_intervention_id_max": max(prefix_rows_by_intervention_id.values()) if prefix_rows_by_intervention_id else None,
        },
        "build_report_checks": build_report_checks,
        "validation_errors_count": len(all_errors),
        "validation_error_type_counts": dict(error_type_counts),
        "validation_errors": all_errors,
        "passed": (
            len(json_errors) == 0
            and len(all_errors) == 0
        ),
    }

    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== TEMPORAL PREFIX VALIDATION ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Rows: {len(records)}")
    print(f"JSON errors: {len(json_errors)}")
    print(f"Duplicate prefix IDs: {len(duplicate_prefix_ids)}")
    print(f"Validation errors: {len(all_errors)}")
    print(f"Report written to: {OUTPUT_REPORT_PATH}")

    print("\n=== COUNTS ===")
    print("variant:", dict(variant_counts))
    print("intervention_type:", dict(intervention_type_counts))
    print("temporal_issue_state:", dict(temporal_issue_state_counts))
    print("final_issue_state:", dict(final_issue_state_counts))

    if build_report_checks:
        print("\n=== BUILD REPORT CHECKS ===")
        for key, value in build_report_checks.items():
            print(f"{key}: {value}")

    if all_errors:
        print("\n=== FIRST 25 ERRORS ===")
        for error in all_errors[:25]:
            print(json.dumps(error, indent=2))

    if report["passed"]:
        print("\n✅ PASSED: temporal prefixes dataset is clean.")
    else:
        print("\n❌ FAILED: fix temporal prefix errors before embedding.")


if __name__ == "__main__":
    main()