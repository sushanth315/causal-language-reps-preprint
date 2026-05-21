import json
from pathlib import Path
from collections import Counter, defaultdict

# -----------------------------
# CONFIG
# -----------------------------

INPUT_PATH = Path("data/raw/raw_gold_dataset.jsonl")
OUTPUT_PATH = Path("outputs/validation/raw_gold_validation_report.json")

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

ALLOWED_GUEST_SENTIMENTS = {
    "satisfied",
    "neutral",
    "dissatisfied",
}

ALLOWED_DEPARTMENTS = {
    "maintenance",
    "it_support",
    "housekeeping",
    "billing",
    "security",
    "front_desk",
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
    "domain",
    "original_sequence",
    "ground_truth",
}

REQUIRED_GROUND_TRUTH_FIELDS = {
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
    try:
        return int(sequence_id.replace("hotel_", ""))
    except Exception:
        return None


def validate_record(record):
    errors = []
    sequence_id = record.get("sequence_id", "UNKNOWN")

    # Top-level fields
    missing_top = REQUIRED_TOP_LEVEL_FIELDS - set(record.keys())
    if missing_top:
        errors.append({
            "sequence_id": sequence_id,
            "type": "missing_top_level_fields",
            "details": sorted(missing_top),
        })
        return errors

    # Domain
    if record.get("domain") != "hotel":
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_domain",
            "details": record.get("domain"),
        })

    # Sequence
    sequence = record.get("original_sequence")

    if not isinstance(sequence, list):
        errors.append({
            "sequence_id": sequence_id,
            "type": "original_sequence_not_list",
            "details": type(sequence).__name__,
        })
    else:
        if not (5 <= len(sequence) <= 7):
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_step_count",
                "details": len(sequence),
            })

        expected_ts = list(range(1, len(sequence) + 1))
        actual_ts = [step.get("t") for step in sequence if isinstance(step, dict)]

        if actual_ts != expected_ts:
            errors.append({
                "sequence_id": sequence_id,
                "type": "non_continuous_t_values",
                "details": {
                    "expected": expected_ts,
                    "actual": actual_ts,
                },
            })

        for i, step in enumerate(sequence, start=1):
            if not isinstance(step, dict):
                errors.append({
                    "sequence_id": sequence_id,
                    "type": "step_not_object",
                    "details": {"step_index": i},
                })
                continue

            if "t" not in step or "text" not in step:
                errors.append({
                    "sequence_id": sequence_id,
                    "type": "step_missing_t_or_text",
                    "details": step,
                })

            text = step.get("text")
            if not isinstance(text, str) or not text.strip():
                errors.append({
                    "sequence_id": sequence_id,
                    "type": "empty_step_text",
                    "details": {"step_index": i},
                })

    # Ground truth
    gt = record.get("ground_truth")

    if not isinstance(gt, dict):
        errors.append({
            "sequence_id": sequence_id,
            "type": "ground_truth_not_object",
            "details": type(gt).__name__,
        })
        return errors

    missing_gt = REQUIRED_GROUND_TRUTH_FIELDS - set(gt.keys())
    if missing_gt:
        errors.append({
            "sequence_id": sequence_id,
            "type": "missing_ground_truth_fields",
            "details": sorted(missing_gt),
        })
        return errors

    issue_type = gt.get("issue_type")
    issue_state = gt.get("issue_state")
    resolution_delay = gt.get("resolution_delay")
    assigned_department = gt.get("assigned_department")
    guest_sentiment = gt.get("guest_sentiment")
    root_cause = gt.get("root_cause")

    # Allowed values
    if issue_type not in ALLOWED_ISSUE_TYPES:
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_issue_type",
            "details": issue_type,
        })

    if issue_state not in ALLOWED_ISSUE_STATES:
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_issue_state",
            "details": issue_state,
        })

    if resolution_delay not in ALLOWED_RESOLUTION_DELAYS:
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_resolution_delay",
            "details": resolution_delay,
        })

    if assigned_department not in ALLOWED_DEPARTMENTS:
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_assigned_department",
            "details": assigned_department,
        })

    if guest_sentiment not in ALLOWED_GUEST_SENTIMENTS:
        errors.append({
            "sequence_id": sequence_id,
            "type": "invalid_guest_sentiment",
            "details": guest_sentiment,
        })

    # Department mapping
    expected_department = EXPECTED_DEPARTMENT_BY_ISSUE.get(issue_type)
    if expected_department and assigned_department != expected_department:
        errors.append({
            "sequence_id": sequence_id,
            "type": "department_mismatch",
            "details": {
                "issue_type": issue_type,
                "assigned_department": assigned_department,
                "expected_department": expected_department,
            },
        })

    # Root cause quality
    if not isinstance(root_cause, str) or not root_cause.strip():
        errors.append({
            "sequence_id": sequence_id,
            "type": "empty_root_cause",
            "details": root_cause,
        })
    elif " " in root_cause:
        errors.append({
            "sequence_id": sequence_id,
            "type": "root_cause_not_snake_case",
            "details": root_cause,
        })

    # Label consistency rules
    # These are strict rules based on your dataset design.

    if issue_state == "resolved":
        if resolution_delay == "delayed":
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_label_combo",
                "details": "resolved should not use delayed; use on_time or late",
            })

    if issue_state == "partially_resolved":
        if guest_sentiment == "satisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_label_combo",
                "details": "partially_resolved should not have satisfied sentiment",
            })

    if issue_state == "unresolved":
        if resolution_delay != "delayed":
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_label_combo",
                "details": "unresolved must use delayed",
            })
        if guest_sentiment != "dissatisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_label_combo",
                "details": "unresolved must have dissatisfied sentiment",
            })

    if issue_state == "pending":
        if resolution_delay != "delayed":
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_label_combo",
                "details": "pending must use delayed",
            })
        if guest_sentiment != "dissatisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": "invalid_label_combo",
                "details": "pending must have dissatisfied sentiment",
            })

    if resolution_delay == "on_time" and issue_state == "resolved":
        # Your dataset allows rare resolved + on_time + neutral/dissatisfied,
        # but we flag it for review because it is usually suspicious.
        if guest_sentiment != "satisfied":
            errors.append({
                "sequence_id": sequence_id,
                "type": "suspicious_label_combo",
                "details": "resolved + on_time usually should be satisfied",
            })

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

    issue_type_counts = Counter()
    issue_state_counts = Counter()
    resolution_delay_counts = Counter()
    assigned_department_counts = Counter()
    guest_sentiment_counts = Counter()

    combo_counts = Counter()

    for record in records:
        sequence_id = record.get("sequence_id", "UNKNOWN")
        sequence_ids.append(sequence_id)

        numeric_id = extract_numeric_id(sequence_id)
        if numeric_id is not None:
            numeric_ids.append(numeric_id)

        gt = record.get("ground_truth", {})
        if isinstance(gt, dict):
            issue_type_counts[gt.get("issue_type")] += 1
            issue_state_counts[gt.get("issue_state")] += 1
            resolution_delay_counts[gt.get("resolution_delay")] += 1
            assigned_department_counts[gt.get("assigned_department")] += 1
            guest_sentiment_counts[gt.get("guest_sentiment")] += 1

            combo = (
                gt.get("issue_state"),
                gt.get("resolution_delay"),
                gt.get("guest_sentiment"),
            )
            combo_counts[str(combo)] += 1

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
            "issue_type": dict(issue_type_counts),
            "issue_state": dict(issue_state_counts),
            "resolution_delay": dict(resolution_delay_counts),
            "assigned_department": dict(assigned_department_counts),
            "guest_sentiment": dict(guest_sentiment_counts),
            "state_delay_sentiment_combos": dict(combo_counts),
        },
        "validation_errors_count": len(all_errors),
        "validation_error_type_counts": dict(error_type_counts),
        "validation_errors": all_errors,
        "passed": (
            len(json_errors) == 0
            and len(duplicate_sequence_ids) == 0
            and len(missing_ids) == 0
            and len(all_errors) == 0
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== RAW GOLD DATASET VALIDATION ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Records: {len(records)}")
    print(f"JSON errors: {len(json_errors)}")
    print(f"Duplicate sequence IDs: {len(duplicate_sequence_ids)}")
    print(f"Missing IDs: {len(missing_ids)}")
    print(f"Validation errors: {len(all_errors)}")
    print(f"Report written to: {OUTPUT_PATH}")

    print("\n=== LABEL COUNTS ===")
    print("issue_type:", dict(issue_type_counts))
    print("issue_state:", dict(issue_state_counts))
    print("resolution_delay:", dict(resolution_delay_counts))
    print("guest_sentiment:", dict(guest_sentiment_counts))

    if all_errors:
        print("\n=== ERROR TYPES ===")
        for error_type, count in error_type_counts.items():
            print(f"{error_type}: {count}")

        print("\n=== FIRST 20 ERRORS ===")
        for error in all_errors[:20]:
            print(json.dumps(error, indent=2))

    if report["passed"]:
        print("\n✅ PASSED: raw gold dataset is clean.")
    else:
        print("\n❌ FAILED: fix errors before freezing raw gold dataset.")


if __name__ == "__main__":
    main()