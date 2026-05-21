#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter, defaultdict
from copy import deepcopy
from typing import Any, Dict, List, Tuple, Optional


PREFIX_PATH = Path("data/processed/silver_temporal_prefixes.jsonl")
SOURCE_PATH = Path("data/processed/silver_temporal_dataset.jsonl")
REPORT_PATH = Path("outputs/validation/silver_temporal_prefixes_validation_report.json")

EXPECTED_RECORDS = 520
EXPECTED_PREFIX_ROWS = 5522
EXPECTED_VARIANT_COUNTS = {
    "original": 2761,
    "intervened": 2761,
}

ALLOWED_INTERVENTION_TYPES = {
    "issue_type_change",
    "state_change",
    "event_removal",
    "temporal_reorder",
}

ALLOWED_VARIANTS = {
    "original",
    "intervened",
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
}

ALLOWED_ASSIGNED_DEPARTMENTS = {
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

STATE_FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]

PREFIX_REQUIRED_FIELDS = [
    "prefix_id",
    "sequence_id",
    "intervention_id",
    "intervention_type",
    "variant",
    "t",
    "num_events_in_prefix",
    "total_events",
    "prefix_text",
    "silver_temporal_state",
    "silver_final_ground_truth",
]


def read_jsonl_with_errors(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = []
    errors = []

    if not path.exists():
        errors.append({
            "type": "missing_file",
            "details": f"Missing file: {path}",
        })
        return rows, errors

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()

            if not raw:
                continue

            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as e:
                errors.append({
                    "type": "json_error",
                    "line": line_num,
                    "details": str(e),
                })

    return rows, errors


def get_event_t(event: Any, fallback_t: int) -> int:
    if isinstance(event, dict):
        value = event.get("t", fallback_t)
        try:
            return int(value)
        except Exception:
            return fallback_t

    return fallback_t


def get_event_text(event: Any) -> str:
    if isinstance(event, str):
        return event

    if isinstance(event, dict):
        if "text" in event:
            return str(event["text"])

        return json.dumps(event, ensure_ascii=False, sort_keys=True)

    return str(event)


def build_prefix_text(events: List[Any], t: int) -> str:
    lines = []

    for idx, event in enumerate(events[:t], start=1):
        event_t = get_event_t(event, idx)
        event_text = get_event_text(event)
        lines.append(f"t={event_t}: {event_text}")

    return "\n".join(lines)


def normalize_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def add_error(
    errors: List[Dict[str, Any]],
    row: Optional[Dict[str, Any]],
    error_type: str,
    details: str,
    line_num: Optional[int] = None,
) -> None:
    item = {
        "type": error_type,
        "details": details,
    }

    if line_num is not None:
        item["line"] = line_num

    if row:
        item["prefix_id"] = row.get("prefix_id")
        item["sequence_id"] = row.get("sequence_id")
        item["intervention_id"] = row.get("intervention_id")
        item["variant"] = row.get("variant")
        item["t"] = row.get("t")

    errors.append(item)


def add_warning(
    warnings: List[Dict[str, Any]],
    row: Dict[str, Any],
    warning_type: str,
    details: str,
) -> None:
    warnings.append({
        "prefix_id": row.get("prefix_id"),
        "sequence_id": row.get("sequence_id"),
        "intervention_id": row.get("intervention_id"),
        "variant": row.get("variant"),
        "t": row.get("t"),
        "type": warning_type,
        "details": details,
    })


def is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def validate_state_schema(
    state: Any,
    row: Dict[str, Any],
    errors: List[Dict[str, Any]],
    context: str,
    final_state: bool = False,
) -> None:
    if not isinstance(state, dict):
        add_error(errors, row, "invalid_state_type", f"{context} is not a dict.")
        return

    state_keys = set(state.keys())
    expected_keys = set(STATE_FIELDS)

    missing = expected_keys - state_keys
    extra = state_keys - expected_keys

    if missing:
        add_error(
            errors,
            row,
            "missing_state_fields",
            f"{context} missing fields: {sorted(missing)}",
        )

    if extra:
        add_error(
            errors,
            row,
            "extra_state_fields",
            f"{context} has extra fields: {sorted(extra)}",
        )

    if missing or extra:
        return

    room = state["room"]
    issue_type = state["issue_type"]
    issue_state = state["issue_state"]
    resolution_delay = state["resolution_delay"]
    assigned_department = state["assigned_department"]
    root_cause = state["root_cause"]
    guest_sentiment = state["guest_sentiment"]

    if not is_non_empty_string(room):
        add_error(errors, row, "invalid_room", f"{context}.room must be a non-empty string.")

    if issue_type is not None and issue_type not in ALLOWED_ISSUE_TYPES:
        add_error(
            errors,
            row,
            "invalid_issue_type",
            f"{context}.issue_type has invalid value: {issue_type}",
        )

    allowed_issue_states = ALLOWED_FINAL_ISSUE_STATES if final_state else ALLOWED_TEMPORAL_ISSUE_STATES

    if issue_state is not None and issue_state not in allowed_issue_states:
        add_error(
            errors,
            row,
            "invalid_issue_state",
            f"{context}.issue_state has invalid value: {issue_state}",
        )

    if resolution_delay is not None and resolution_delay not in ALLOWED_RESOLUTION_DELAYS:
        add_error(
            errors,
            row,
            "invalid_resolution_delay",
            f"{context}.resolution_delay has invalid value: {resolution_delay}",
        )

    if assigned_department is not None and assigned_department not in ALLOWED_ASSIGNED_DEPARTMENTS:
        add_error(
            errors,
            row,
            "invalid_assigned_department",
            f"{context}.assigned_department has invalid value: {assigned_department}",
        )

    if root_cause is not None and not isinstance(root_cause, str):
        add_error(
            errors,
            row,
            "invalid_root_cause",
            f"{context}.root_cause must be string or null.",
        )

    if guest_sentiment is not None and guest_sentiment not in ALLOWED_GUEST_SENTIMENTS:
        add_error(
            errors,
            row,
            "invalid_guest_sentiment",
            f"{context}.guest_sentiment has invalid value: {guest_sentiment}",
        )


def add_quality_warnings(
    row: Dict[str, Any],
    warnings: List[Dict[str, Any]],
) -> None:
    state = row.get("silver_temporal_state")

    if not isinstance(state, dict):
        return

    t = row.get("t")
    issue_state = state.get("issue_state")
    assigned_department = state.get("assigned_department")
    resolution_delay = state.get("resolution_delay")
    guest_sentiment = state.get("guest_sentiment")
    root_cause = state.get("root_cause")

    if issue_state == "assigned" and assigned_department is None:
        add_warning(
            warnings,
            row,
            "assigned_state_with_null_department",
            "State is assigned but assigned_department is null.",
        )

    if issue_state in {"resolved", "partially_resolved"} and resolution_delay is None:
        add_warning(
            warnings,
            row,
            "resolved_like_state_with_null_delay",
            "Resolved/partially_resolved state usually should have delay set.",
        )

    if issue_state == "resolved" and resolution_delay == "delayed":
        add_warning(
            warnings,
            row,
            "resolved_with_delayed",
            "Resolved state with delayed resolution is possible but should be inspected as silver quality noise.",
        )

    if issue_state == "pending" and guest_sentiment != "dissatisfied":
        add_warning(
            warnings,
            row,
            "pending_without_dissatisfied_sentiment",
            "Pending state usually should have dissatisfied guest sentiment.",
        )

    if issue_state == "partially_resolved" and guest_sentiment == "satisfied":
        add_warning(
            warnings,
            row,
            "partially_resolved_with_satisfied_sentiment",
            "Partially resolved state with satisfied sentiment may be inconsistent.",
        )

    if isinstance(t, int) and t <= 2 and root_cause not in {None, ""}:
        add_warning(
            warnings,
            row,
            "early_root_cause",
            "Root cause appears early in the sequence. This may be valid, but should be treated as silver quality noise.",
        )


def build_source_index(source_rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    source_index = {}

    for row in source_rows:
        intervention_id = row.get("intervention_id")

        if not intervention_id:
            continue

        source_index[(intervention_id, "original")] = {
            "sequence_id": row.get("sequence_id"),
            "intervention_type": row.get("intervention_type"),
            "events": row.get("original_sequence", []),
            "temporal_states": row.get("silver_original_temporal_states", []),
            "final_ground_truth": row.get("silver_original_ground_truth", {}),
        }

        source_index[(intervention_id, "intervened")] = {
            "sequence_id": row.get("sequence_id"),
            "intervention_type": row.get("intervention_type"),
            "events": row.get("intervened_sequence", []),
            "temporal_states": row.get("silver_intervened_temporal_states", []),
            "final_ground_truth": row.get("silver_expected_ground_truth", {}),
        }

    return source_index


def validate_prefixes(
    prefix_rows: List[Dict[str, Any]],
    source_rows: List[Dict[str, Any]],
    initial_errors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    errors = list(initial_errors)
    warnings = []

    source_index = build_source_index(source_rows)

    seen_prefix_ids = set()
    groups = defaultdict(list)

    counts = {
        "variant": Counter(),
        "intervention_type": Counter(),
        "temporal_issue_state": Counter(),
        "final_issue_state": Counter(),
        "silver_temporal_state_rows": 0,
    }

    for line_num, row in enumerate(prefix_rows, start=1):
        if not isinstance(row, dict):
            add_error(errors, None, "invalid_row_type", "Row is not a JSON object.", line_num)
            continue

        missing = [field for field in PREFIX_REQUIRED_FIELDS if field not in row]

        if missing:
            add_error(
                errors,
                row,
                "missing_prefix_fields",
                f"Missing required fields: {missing}",
                line_num,
            )
            continue

        prefix_id = row["prefix_id"]
        sequence_id = row["sequence_id"]
        intervention_id = row["intervention_id"]
        intervention_type = row["intervention_type"]
        variant = row["variant"]
        t = row["t"]
        num_events_in_prefix = row["num_events_in_prefix"]
        total_events = row["total_events"]
        prefix_text = row["prefix_text"]
        silver_temporal_state = row["silver_temporal_state"]
        silver_final_ground_truth = row["silver_final_ground_truth"]

        if prefix_id in seen_prefix_ids:
            add_error(errors, row, "duplicate_prefix_id", f"Duplicate prefix_id: {prefix_id}", line_num)
        else:
            seen_prefix_ids.add(prefix_id)

        if not is_non_empty_string(prefix_id):
            add_error(errors, row, "invalid_prefix_id", "prefix_id must be a non-empty string.", line_num)

        if not is_non_empty_string(sequence_id):
            add_error(errors, row, "invalid_sequence_id", "sequence_id must be a non-empty string.", line_num)

        if not is_non_empty_string(intervention_id):
            add_error(errors, row, "invalid_intervention_id", "intervention_id must be a non-empty string.", line_num)

        if intervention_type not in ALLOWED_INTERVENTION_TYPES:
            add_error(
                errors,
                row,
                "invalid_intervention_type",
                f"Invalid intervention_type: {intervention_type}",
                line_num,
            )

        if variant not in ALLOWED_VARIANTS:
            add_error(errors, row, "invalid_variant", f"Invalid variant: {variant}", line_num)

        if not isinstance(t, int) or t < 1:
            add_error(errors, row, "invalid_t", "t must be a positive integer.", line_num)

        if not isinstance(num_events_in_prefix, int) or num_events_in_prefix < 1:
            add_error(
                errors,
                row,
                "invalid_num_events_in_prefix",
                "num_events_in_prefix must be a positive integer.",
                line_num,
            )

        if not isinstance(total_events, int) or total_events < 1:
            add_error(errors, row, "invalid_total_events", "total_events must be a positive integer.", line_num)

        if isinstance(t, int) and isinstance(num_events_in_prefix, int):
            if num_events_in_prefix != t:
                add_error(
                    errors,
                    row,
                    "prefix_length_mismatch",
                    f"num_events_in_prefix {num_events_in_prefix} != t {t}",
                    line_num,
                )

        if isinstance(t, int) and isinstance(total_events, int):
            if t > total_events:
                add_error(
                    errors,
                    row,
                    "t_exceeds_total_events",
                    f"t {t} > total_events {total_events}",
                    line_num,
                )

        expected_prefix_id = None
        if is_non_empty_string(intervention_id) and variant in ALLOWED_VARIANTS and isinstance(t, int):
            expected_prefix_id = f"{intervention_id}_{variant}_t{t:02d}"

            if prefix_id != expected_prefix_id:
                add_error(
                    errors,
                    row,
                    "prefix_id_format_mismatch",
                    f"Expected prefix_id {expected_prefix_id}, found {prefix_id}",
                    line_num,
                )

        if not is_non_empty_string(prefix_text):
            add_error(errors, row, "empty_prefix_text", "prefix_text must be non-empty.", line_num)

        validate_state_schema(
            silver_temporal_state,
            row,
            errors,
            context="silver_temporal_state",
            final_state=False,
        )

        validate_state_schema(
            silver_final_ground_truth,
            row,
            errors,
            context="silver_final_ground_truth",
            final_state=True,
        )

        if isinstance(silver_temporal_state, dict):
            counts["silver_temporal_state_rows"] += 1
            counts["temporal_issue_state"][silver_temporal_state.get("issue_state")] += 1

        if isinstance(silver_final_ground_truth, dict):
            counts["final_issue_state"][silver_final_ground_truth.get("issue_state")] += 1

        if variant in ALLOWED_VARIANTS:
            counts["variant"][variant] += 1

        if intervention_type in ALLOWED_INTERVENTION_TYPES:
            counts["intervention_type"][intervention_type] += 1

        group_key = (intervention_id, variant)

        if is_non_empty_string(intervention_id) and variant in ALLOWED_VARIANTS and isinstance(t, int):
            groups[group_key].append(t)

        source_key = (intervention_id, variant)

        if source_index:
            if source_key not in source_index:
                add_error(
                    errors,
                    row,
                    "missing_source_variant",
                    f"Could not find source row for {source_key}",
                    line_num,
                )
            else:
                source = source_index[source_key]
                source_events = source["events"]
                source_states = source["temporal_states"]
                source_final = source["final_ground_truth"]

                if sequence_id != source["sequence_id"]:
                    add_error(
                        errors,
                        row,
                        "source_sequence_id_mismatch",
                        f"Prefix sequence_id {sequence_id} != source sequence_id {source['sequence_id']}",
                        line_num,
                    )

                if intervention_type != source["intervention_type"]:
                    add_error(
                        errors,
                        row,
                        "source_intervention_type_mismatch",
                        f"Prefix intervention_type {intervention_type} != source intervention_type {source['intervention_type']}",
                        line_num,
                    )

                if isinstance(total_events, int) and total_events != len(source_events):
                    add_error(
                        errors,
                        row,
                        "source_total_events_mismatch",
                        f"Prefix total_events {total_events} != source events length {len(source_events)}",
                        line_num,
                    )

                if isinstance(t, int) and 1 <= t <= len(source_events):
                    expected_text = build_prefix_text(source_events, t)

                    if prefix_text != expected_text:
                        add_error(
                            errors,
                            row,
                            "prefix_text_source_mismatch",
                            "prefix_text does not match source sequence prefix.",
                            line_num,
                        )

                if isinstance(t, int) and 1 <= t <= len(source_states):
                    source_state_obj = source_states[t - 1]

                    if isinstance(source_state_obj, dict) and "state" in source_state_obj:
                        expected_state = source_state_obj["state"]

                        if normalize_json(silver_temporal_state) != normalize_json(expected_state):
                            add_error(
                                errors,
                                row,
                                "temporal_state_source_mismatch",
                                "silver_temporal_state does not match source temporal state.",
                                line_num,
                            )
                    else:
                        add_error(
                            errors,
                            row,
                            "invalid_source_temporal_state",
                            f"Source temporal state at t={t} missing `state`.",
                            line_num,
                        )

                if normalize_json(silver_final_ground_truth) != normalize_json(source_final):
                    add_error(
                        errors,
                        row,
                        "final_ground_truth_source_mismatch",
                        "silver_final_ground_truth does not match source final silver ground truth.",
                        line_num,
                    )

                if isinstance(t, int) and isinstance(total_events, int) and t == total_events:
                    if normalize_json(silver_temporal_state) != normalize_json(silver_final_ground_truth):
                        add_error(
                            errors,
                            row,
                            "final_prefix_state_mismatch",
                            "Final prefix silver_temporal_state must equal silver_final_ground_truth.",
                            line_num,
                        )

        add_quality_warnings(row, warnings)

    for group_key, t_values in groups.items():
        intervention_id, variant = group_key

        sorted_t = sorted(t_values)

        if not sorted_t:
            continue

        expected_t = list(range(1, max(sorted_t) + 1))

        if sorted_t != expected_t:
            errors.append({
                "type": "non_continuous_t_values",
                "intervention_id": intervention_id,
                "variant": variant,
                "details": f"Expected t values {expected_t}, found {sorted_t}",
            })

    source_intervention_ids = {
        row.get("intervention_id")
        for row in source_rows
        if row.get("intervention_id")
    }

    report = {
        "input": str(PREFIX_PATH),
        "source": str(SOURCE_PATH),
        "rows": len(prefix_rows),
        "expected_rows": EXPECTED_PREFIX_ROWS,
        "source_records": len(source_rows),
        "expected_source_records": EXPECTED_RECORDS,
        "json_errors": len(initial_errors),
        "duplicate_prefix_ids": len(prefix_rows) - len(seen_prefix_ids),
        "hard_errors": len(errors),
        "warnings": len(warnings),
        "counts": {
            "variant": dict(counts["variant"]),
            "intervention_type": dict(counts["intervention_type"]),
            "temporal_issue_state": dict(counts["temporal_issue_state"]),
            "final_issue_state": dict(counts["final_issue_state"]),
            "silver_temporal_state_rows": counts["silver_temporal_state_rows"],
            "num_prefix_groups": len(groups),
            "num_source_intervention_ids": len(source_intervention_ids),
        },
        "expected_variant_counts": EXPECTED_VARIANT_COUNTS,
        "variant_counts_match": dict(counts["variant"]) == EXPECTED_VARIANT_COUNTS,
        "row_count_match": len(prefix_rows) == EXPECTED_PREFIX_ROWS,
        "source_record_count_match": len(source_rows) == EXPECTED_RECORDS,
        "first_100_errors": errors[:100],
        "first_100_warnings": warnings[:100],
    }

    return report


def main() -> None:
    prefix_rows, prefix_json_errors = read_jsonl_with_errors(PREFIX_PATH)
    source_rows, source_json_errors = read_jsonl_with_errors(SOURCE_PATH)

    initial_errors = prefix_json_errors + source_json_errors

    report = validate_prefixes(
        prefix_rows=prefix_rows,
        source_rows=source_rows,
        initial_errors=initial_errors,
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== SILVER TEMPORAL PREFIX VALIDATION ===")
    print(f"Input: {PREFIX_PATH}")
    print(f"Source: {SOURCE_PATH}")
    print(f"Rows: {report['rows']} / expected {report['expected_rows']}")
    print(f"Source records: {report['source_records']} / expected {report['expected_source_records']}")
    print(f"JSON errors: {report['json_errors']}")
    print(f"Duplicate prefix IDs: {report['duplicate_prefix_ids']}")
    print(f"Hard errors: {report['hard_errors']}")
    print(f"Warnings: {report['warnings']}")
    print(f"Report written to: {REPORT_PATH}")

    print("\n=== COUNTS ===")
    print(f"variant: {report['counts']['variant']}")
    print(f"intervention_type: {report['counts']['intervention_type']}")
    print(f"temporal_issue_state: {report['counts']['temporal_issue_state']}")
    print(f"final_issue_state: {report['counts']['final_issue_state']}")
    print(f"silver_temporal_state_rows: {report['counts']['silver_temporal_state_rows']}")
    print(f"num_prefix_groups: {report['counts']['num_prefix_groups']}")
    print(f"num_source_intervention_ids: {report['counts']['num_source_intervention_ids']}")
    print(f"variant_counts_match: {report['variant_counts_match']}")
    print(f"row_count_match: {report['row_count_match']}")
    print(f"source_record_count_match: {report['source_record_count_match']}")

    if report["hard_errors"] > 0:
        print("\n=== FIRST 25 HARD ERRORS ===")
        for error in report["first_100_errors"][:25]:
            print(json.dumps(error, indent=2, ensure_ascii=False))

        print("\n❌ FAILED: silver temporal prefixes are not structurally clean.")
        return

    if report["warnings"] > 0:
        print("\n=== FIRST 25 WARNINGS ===")
        for warning in report["first_100_warnings"][:25]:
            print(json.dumps(warning, indent=2, ensure_ascii=False))

    if (
        report["row_count_match"]
        and report["variant_counts_match"]
        and report["source_record_count_match"]
    ):
        print("\n✅ PASSED: silver temporal prefixes are structurally clean.")
        if report["warnings"] > 0:
            print("⚠️ Passed with warnings. These are silver quality issues, not blockers.")
    else:
        print("\n❌ FAILED: row counts or variant counts do not match expected values.")


if __name__ == "__main__":
    main()