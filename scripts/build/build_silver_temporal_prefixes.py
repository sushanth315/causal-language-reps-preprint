#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter
from copy import deepcopy
from typing import Any, Dict, List, Tuple


INPUT_PATH = Path("data/processed/silver_temporal_dataset.jsonl")
OUTPUT_PATH = Path("data/processed/silver_temporal_prefixes.jsonl")
REPORT_PATH = Path("outputs/validation/silver_temporal_prefixes_build_report.json")


REQUIRED_TOP_LEVEL_FIELDS = [
    "sequence_id",
    "intervention_id",
    "intervention_type",
    "original_sequence",
    "intervened_sequence",
    "silver_original_ground_truth",
    "silver_expected_ground_truth",
    "silver_original_temporal_states",
    "silver_intervened_temporal_states",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON error at line {line_num}: {e}")

    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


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

        # Fallback if some future row uses a different event shape.
        return json.dumps(event, ensure_ascii=False, sort_keys=True)

    return str(event)


def build_prefix_text(events: List[Any], t: int) -> str:
    prefix_events = events[:t]
    lines = []

    for idx, event in enumerate(prefix_events, start=1):
        event_t = get_event_t(event, idx)
        event_text = get_event_text(event)
        lines.append(f"t={event_t}: {event_text}")

    return "\n".join(lines)


def extract_state_at_t(
    temporal_states: List[Dict[str, Any]],
    t: int,
) -> Dict[str, Any]:
    item = temporal_states[t - 1]

    if not isinstance(item, dict):
        raise ValueError(f"Temporal state at t={t} is not a dict.")

    if "state" not in item:
        raise ValueError(f"Temporal state at t={t} is missing `state`.")

    return deepcopy(item["state"])


def validate_record_minimal(row: Dict[str, Any], line_idx: int) -> List[str]:
    errors = []

    for field in REQUIRED_TOP_LEVEL_FIELDS:
        if field not in row:
            errors.append(f"line {line_idx}: missing required field `{field}`")

    if errors:
        return errors

    original_sequence = row["original_sequence"]
    intervened_sequence = row["intervened_sequence"]
    silver_original_temporal_states = row["silver_original_temporal_states"]
    silver_intervened_temporal_states = row["silver_intervened_temporal_states"]

    if not isinstance(original_sequence, list):
        errors.append(f"line {line_idx}: original_sequence is not a list")

    if not isinstance(intervened_sequence, list):
        errors.append(f"line {line_idx}: intervened_sequence is not a list")

    if not isinstance(silver_original_temporal_states, list):
        errors.append(f"line {line_idx}: silver_original_temporal_states is not a list")

    if not isinstance(silver_intervened_temporal_states, list):
        errors.append(f"line {line_idx}: silver_intervened_temporal_states is not a list")

    if errors:
        return errors

    if len(original_sequence) != len(silver_original_temporal_states):
        errors.append(
            f"line {line_idx}: original sequence length "
            f"{len(original_sequence)} != silver original temporal states length "
            f"{len(silver_original_temporal_states)}"
        )

    if len(intervened_sequence) != len(silver_intervened_temporal_states):
        errors.append(
            f"line {line_idx}: intervened sequence length "
            f"{len(intervened_sequence)} != silver intervened temporal states length "
            f"{len(silver_intervened_temporal_states)}"
        )

    return errors


def build_prefix_rows_for_variant(
    row: Dict[str, Any],
    variant: str,
    events: List[Any],
    temporal_states: List[Dict[str, Any]],
    silver_final_ground_truth: Dict[str, Any],
) -> List[Dict[str, Any]]:
    sequence_id = row["sequence_id"]
    intervention_id = row["intervention_id"]
    intervention_type = row["intervention_type"]

    total_events = len(events)
    prefix_rows = []

    for t in range(1, total_events + 1):
        prefix_id = f"{intervention_id}_{variant}_t{t:02d}"

        prefix_row = {
            "prefix_id": prefix_id,
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "variant": variant,
            "t": t,
            "num_events_in_prefix": t,
            "total_events": total_events,
            "prefix_text": build_prefix_text(events, t),
            "silver_temporal_state": extract_state_at_t(temporal_states, t),
            "silver_final_ground_truth": deepcopy(silver_final_ground_truth),
        }

        prefix_rows.append(prefix_row)

    return prefix_rows


def build_silver_temporal_prefixes(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    output_rows = []
    errors = []

    variant_counts = Counter()
    intervention_type_counts = Counter()
    input_intervention_counts = Counter()

    expected_original_prefix_rows = 0
    expected_intervened_prefix_rows = 0

    seen_prefix_ids = set()

    for line_idx, row in enumerate(rows, start=1):
        row_errors = validate_record_minimal(row, line_idx)

        if row_errors:
            errors.extend(row_errors)
            continue

        sequence_id = row["sequence_id"]
        intervention_id = row["intervention_id"]
        intervention_type = row["intervention_type"]

        input_intervention_counts[intervention_type] += 1

        original_sequence = row["original_sequence"]
        intervened_sequence = row["intervened_sequence"]

        silver_original_temporal_states = row["silver_original_temporal_states"]
        silver_intervened_temporal_states = row["silver_intervened_temporal_states"]

        silver_original_ground_truth = row["silver_original_ground_truth"]
        silver_expected_ground_truth = row["silver_expected_ground_truth"]

        expected_original_prefix_rows += len(original_sequence)
        expected_intervened_prefix_rows += len(intervened_sequence)

        try:
            original_prefix_rows = build_prefix_rows_for_variant(
                row=row,
                variant="original",
                events=original_sequence,
                temporal_states=silver_original_temporal_states,
                silver_final_ground_truth=silver_original_ground_truth,
            )

            intervened_prefix_rows = build_prefix_rows_for_variant(
                row=row,
                variant="intervened",
                events=intervened_sequence,
                temporal_states=silver_intervened_temporal_states,
                silver_final_ground_truth=silver_expected_ground_truth,
            )

            combined = original_prefix_rows + intervened_prefix_rows

            for prefix_row in combined:
                prefix_id = prefix_row["prefix_id"]

                if prefix_id in seen_prefix_ids:
                    errors.append(
                        f"duplicate prefix_id `{prefix_id}` "
                        f"for sequence_id={sequence_id}, intervention_id={intervention_id}"
                    )
                    continue

                seen_prefix_ids.add(prefix_id)
                output_rows.append(prefix_row)

                variant_counts[prefix_row["variant"]] += 1
                intervention_type_counts[prefix_row["intervention_type"]] += 1

        except Exception as e:
            errors.append(
                f"failed to build prefixes for sequence_id={sequence_id}, "
                f"intervention_id={intervention_id}: {e}"
            )

    expected_total_prefix_rows = expected_original_prefix_rows + expected_intervened_prefix_rows
    actual_total_prefix_rows = len(output_rows)

    report = {
        "input_path": str(INPUT_PATH),
        "output_path": str(OUTPUT_PATH),
        "input_records": len(rows),
        "output_prefix_rows": actual_total_prefix_rows,
        "expected_original_prefix_rows": expected_original_prefix_rows,
        "expected_intervened_prefix_rows": expected_intervened_prefix_rows,
        "expected_total_prefix_rows": expected_total_prefix_rows,
        "actual_total_prefix_rows": actual_total_prefix_rows,
        "num_prefix_rows_match": actual_total_prefix_rows == expected_total_prefix_rows,
        "variant_counts": dict(variant_counts),
        "intervention_type_counts_over_prefix_rows": dict(intervention_type_counts),
        "input_intervention_type_counts": dict(input_intervention_counts),
        "num_errors": len(errors),
        "errors": errors[:100],
    }

    return output_rows, report


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

    rows = read_jsonl(INPUT_PATH)
    output_rows, report = build_silver_temporal_prefixes(rows)

    write_jsonl(OUTPUT_PATH, output_rows)
    write_report(REPORT_PATH, report)

    print("\n=== SILVER TEMPORAL PREFIX BUILD COMPLETE ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Input records: {report['input_records']}")
    print(f"Output prefix rows: {report['output_prefix_rows']}")
    print(f"Expected prefix rows: {report['expected_total_prefix_rows']}")
    print(f"Prefix rows match expected: {report['num_prefix_rows_match']}")
    print(f"Variant counts: {report['variant_counts']}")
    print(
        "Intervention type counts over prefix rows: "
        f"{report['intervention_type_counts_over_prefix_rows']}"
    )
    print(f"Errors: {report['num_errors']}")

    if report["num_errors"] > 0:
        print("\n=== FIRST ERRORS ===")
        for error in report["errors"][:25]:
            print(f"- {error}")
        print("\n❌ Build completed with errors. Do not freeze this file yet.")
    elif not report["num_prefix_rows_match"]:
        print("\n❌ Prefix row count mismatch. Do not freeze this file yet.")
    else:
        print("\n✅ PASSED: silver temporal prefixes built successfully.")


if __name__ == "__main__":
    main()