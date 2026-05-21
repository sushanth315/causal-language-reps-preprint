import json
from pathlib import Path
from collections import Counter

# -----------------------------
# CONFIG
# -----------------------------

INPUT_PATH = Path("data/processed/gold_temporal_dataset.jsonl")
OUTPUT_PATH = Path("data/processed/temporal_prefixes.jsonl")
REPORT_PATH = Path("outputs/validation/temporal_prefixes_build_report.json")

REQUIRED_TEMPORAL_STATE_FIELDS = {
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
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"JSON parse error in {path} at line {line_number}: {e}"
                ) from e

    return records


def build_prefix_text(sequence, t):
    """
    Build text from event 1 through event t.
    """
    selected_events = sequence[:t]

    lines = []
    for event in selected_events:
        event_t = event["t"]
        text = event["text"].strip()
        lines.append(f"t={event_t}: {text}")

    return "\n".join(lines)


def validate_temporal_state(state_obj, sequence_id, variant, t):
    """
    Lightweight safety check before writing prefix row.
    Full temporal validation was already done earlier,
    but this prevents bad rows from silently entering prefix data.
    """
    if not isinstance(state_obj, dict):
        raise ValueError(
            f"{sequence_id} {variant} t={t}: temporal state object is not a dict"
        )

    if "t" not in state_obj or "state" not in state_obj:
        raise ValueError(
            f"{sequence_id} {variant} t={t}: temporal state missing t/state keys"
        )

    if state_obj["t"] != t:
        raise ValueError(
            f"{sequence_id} {variant} t={t}: temporal state t mismatch "
            f"(found {state_obj['t']})"
        )

    state = state_obj["state"]

    if not isinstance(state, dict):
        raise ValueError(
            f"{sequence_id} {variant} t={t}: state is not a dict"
        )

    missing = REQUIRED_TEMPORAL_STATE_FIELDS - set(state.keys())
    extra = set(state.keys()) - REQUIRED_TEMPORAL_STATE_FIELDS

    if missing:
        raise ValueError(
            f"{sequence_id} {variant} t={t}: state missing fields {sorted(missing)}"
        )

    if extra:
        raise ValueError(
            f"{sequence_id} {variant} t={t}: state has extra fields {sorted(extra)}"
        )

    return state


def build_prefix_rows_for_variant(record, variant):
    """
    variant must be either:
    - original
    - intervened
    """
    sequence_id = record["sequence_id"]
    intervention_id = record["intervention_id"]
    intervention_type = record["intervention_type"]

    if variant == "original":
        sequence = record["original_sequence"]
        temporal_states = record["original_temporal_states"]
        final_ground_truth = record["original_ground_truth"]
    elif variant == "intervened":
        sequence = record["intervened_sequence"]
        temporal_states = record["intervened_temporal_states"]
        final_ground_truth = record["expected_ground_truth"]
    else:
        raise ValueError(f"Unknown variant: {variant}")

    if len(sequence) != len(temporal_states):
        raise ValueError(
            f"{sequence_id} {variant}: sequence length {len(sequence)} != "
            f"temporal state length {len(temporal_states)}"
        )

    rows = []

    for idx in range(len(sequence)):
        t = idx + 1

        state = validate_temporal_state(
            temporal_states[idx],
            sequence_id=sequence_id,
            variant=variant,
            t=t,
        )

        prefix_text = build_prefix_text(sequence, t)

        row = {
            "prefix_id": f"{intervention_id}_{variant}_t{t}",
            "sequence_id": sequence_id,
            "intervention_id": intervention_id,
            "intervention_type": intervention_type,
            "variant": variant,
            "t": t,
            "num_events_in_prefix": t,
            "total_events": len(sequence),
            "prefix_text": prefix_text,
            "temporal_state": state,
            "final_ground_truth": final_ground_truth,

            # Keep intervention metadata for later locality/onset analysis
            "direct_target_variables": record.get("direct_target_variables", []),
            "expected_downstream_variables": record.get("expected_downstream_variables", []),
            "should_remain_constant": record.get("should_remain_constant", []),
        }

        rows.append(row)

    return rows


# -----------------------------
# MAIN
# -----------------------------

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    records = load_jsonl(INPUT_PATH)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_prefix_rows = []

    intervention_type_counts = Counter()
    variant_counts = Counter()
    temporal_state_counts = Counter()
    original_prefix_count = 0
    intervened_prefix_count = 0

    min_prefixes_per_pair = None
    max_prefixes_per_pair = None

    for record in records:
        sequence_id = record["sequence_id"]
        intervention_type = record["intervention_type"]

        original_rows = build_prefix_rows_for_variant(record, "original")
        intervened_rows = build_prefix_rows_for_variant(record, "intervened")

        pair_prefix_count = len(original_rows) + len(intervened_rows)

        if min_prefixes_per_pair is None or pair_prefix_count < min_prefixes_per_pair:
            min_prefixes_per_pair = pair_prefix_count

        if max_prefixes_per_pair is None or pair_prefix_count > max_prefixes_per_pair:
            max_prefixes_per_pair = pair_prefix_count

        original_prefix_count += len(original_rows)
        intervened_prefix_count += len(intervened_rows)

        for row in original_rows + intervened_rows:
            all_prefix_rows.append(row)
            intervention_type_counts[intervention_type] += 1
            variant_counts[row["variant"]] += 1
            temporal_state_counts[row["temporal_state"]["issue_state"]] += 1

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in all_prefix_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input_path": str(INPUT_PATH),
        "output_path": str(OUTPUT_PATH),
        "num_intervention_records": len(records),
        "num_prefix_rows": len(all_prefix_rows),
        "original_prefix_rows": original_prefix_count,
        "intervened_prefix_rows": intervened_prefix_count,
        "variant_counts": dict(variant_counts),
        "intervention_type_counts_over_prefix_rows": dict(intervention_type_counts),
        "temporal_issue_state_counts": dict(temporal_state_counts),
        "min_prefix_rows_per_intervention_pair": min_prefixes_per_pair,
        "max_prefix_rows_per_intervention_pair": max_prefixes_per_pair,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== TEMPORAL PREFIX BUILD COMPLETE ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Intervention records: {len(records)}")
    print(f"Prefix rows: {len(all_prefix_rows)}")
    print(f"Original prefix rows: {original_prefix_count}")
    print(f"Intervened prefix rows: {intervened_prefix_count}")
    print(f"Report written to: {REPORT_PATH}")

    print("\n=== VARIANT COUNTS ===")
    print(dict(variant_counts))

    print("\n=== TEMPORAL ISSUE STATE COUNTS ===")
    print(dict(temporal_state_counts))

    print("\n✅ Done.")


if __name__ == "__main__":
    main()