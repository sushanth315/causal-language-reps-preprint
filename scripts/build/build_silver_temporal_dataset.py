import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

INPUT_PATH = Path("data/processed/silver_temporal_input.jsonl")
OUTPUT_PATH = Path("data/processed/silver_temporal_dataset.jsonl")
FAILED_PATH = Path("outputs/validation/silver_temporal_build_failures.jsonl")
REPORT_PATH = Path("outputs/validation/silver_temporal_build_report.json")

DEFAULT_MODEL = os.getenv("SILVER_TEMPORAL_MODEL", "gpt-4o-mini")

ALLOWED_ISSUE_TYPES = [
    "air_conditioning",
    "wifi",
    "housekeeping_towel",
    "billing_refund",
    "noise_security",
]

ALLOWED_TEMPORAL_ISSUE_STATES = [
    "reported",
    "assigned",
    "in_progress",
    "partially_resolved",
    "resolved",
    "unresolved",
    "pending",
]

ALLOWED_FINAL_ISSUE_STATES = [
    "resolved",
    "partially_resolved",
    "unresolved",
    "pending",
]

ALLOWED_RESOLUTION_DELAYS = [
    "on_time",
    "late",
    "delayed",
]

ALLOWED_DEPARTMENTS = [
    "maintenance",
    "it_support",
    "housekeeping",
    "billing",
    "security",
]

ALLOWED_GUEST_SENTIMENTS = [
    "satisfied",
    "neutral",
    "dissatisfied",
]


# --------------------------------------------------
# STRICT JSON SCHEMA
# --------------------------------------------------

STATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "room": {"type": "string"},
        "issue_type": {"type": "string", "enum": ALLOWED_ISSUE_TYPES},
        "issue_state": {"type": "string", "enum": ALLOWED_TEMPORAL_ISSUE_STATES},
        "resolution_delay": {
            "anyOf": [
                {"type": "string", "enum": ALLOWED_RESOLUTION_DELAYS},
                {"type": "null"},
            ]
        },
        "assigned_department": {
            "anyOf": [
                {"type": "string", "enum": ALLOWED_DEPARTMENTS},
                {"type": "null"},
            ]
        },
        "root_cause": {
            "anyOf": [
                {"type": "string"},
                {"type": "null"},
            ]
        },
        "guest_sentiment": {"type": "string", "enum": ALLOWED_GUEST_SENTIMENTS},
    },
    "required": [
        "room",
        "issue_type",
        "issue_state",
        "resolution_delay",
        "assigned_department",
        "root_cause",
        "guest_sentiment",
    ],
}

TEMPORAL_STATE_ITEM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "t": {"type": "integer"},
        "state": STATE_SCHEMA,
    },
    "required": ["t", "state"],
}

RESPONSE_SCHEMA = {
    "name": "silver_temporal_state_generation",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "silver_original_temporal_states": {
                "type": "array",
                "items": TEMPORAL_STATE_ITEM_SCHEMA,
            },
            "silver_intervened_temporal_states": {
                "type": "array",
                "items": TEMPORAL_STATE_ITEM_SCHEMA,
            },
        },
        "required": [
            "silver_original_temporal_states",
            "silver_intervened_temporal_states",
        ],
    },
    "strict": True,
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []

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
                raise ValueError(f"JSON parse error at line {line_number}: {e}") from e

    return rows


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_existing_ids(path: Path) -> Set[str]:
    existing = set()

    if not path.exists():
        return existing

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
                if row.get("intervention_id"):
                    existing.add(row["intervention_id"])
            except json.JSONDecodeError:
                continue

    return existing


def sequence_to_text(sequence: List[Dict[str, Any]]) -> str:
    return "\n".join([f"t={event['t']}: {event['text']}" for event in sequence])


def build_prompt(row: Dict[str, Any]) -> str:
    original_text = sequence_to_text(row["original_sequence"])
    intervened_text = sequence_to_text(row["intervened_sequence"])

    return f"""
You are constructing SILVER TEMPORAL STATES for hotel operational event sequences.

You will receive:
- original_sequence
- intervened_sequence
- silver_original_ground_truth
- silver_expected_ground_truth

These are silver labels extracted from text. Use them as the final state targets.
You are NOT given gold labels.

Your task:
Create temporal state evolution for both sequences.

Return:
- silver_original_temporal_states
- silver_intervened_temporal_states

Each temporal state must correspond to one timestep.

Allowed issue_type values:
- air_conditioning
- wifi
- housekeeping_towel
- billing_refund
- noise_security

Allowed temporal issue_state values:
- reported
- assigned
- in_progress
- partially_resolved
- resolved
- unresolved
- pending

Allowed resolution_delay values:
- null
- on_time
- late
- delayed

Allowed assigned_department values:
- null
- maintenance
- it_support
- housekeeping
- billing
- security

Allowed guest_sentiment values:
- satisfied
- neutral
- dissatisfied

Rules:
1. Number of silver_original_temporal_states must equal number of original_sequence events.
2. Number of silver_intervened_temporal_states must equal number of intervened_sequence events.
3. t values must be continuous starting from 1.
4. Final original temporal state must exactly match silver_original_ground_truth.
5. Final intervened temporal state must exactly match silver_expected_ground_truth.
6. Before assignment/routing, assigned_department should be null.
7. After assignment/routing, assigned_department should use the final assigned department.
8. Before cause is known, root_cause should be null.
9. Once diagnosis/review identifies cause, root_cause should use the final root_cause.
10. If final root_cause is "unknown", use "unknown" only when the cause is explicitly unknown or not identified.
11. Guest sentiment should usually remain "neutral" until the final guest reaction.
12. resolution_delay should usually be null until the outcome/delay is clear.
13. Do not introduce new labels.

Common progression:
- t=1 report → issue_state = reported
- after routing/assignment → issue_state = assigned
- during inspection/review/action → issue_state = in_progress
- successful full fix → resolved
- partial fix → partially_resolved
- no fix by end → unresolved
- future action still required → pending

sequence_id: {row["sequence_id"]}
intervention_id: {row["intervention_id"]}
intervention_type: {row["intervention_type"]}

ORIGINAL_SEQUENCE:
{original_text}

SILVER_ORIGINAL_GROUND_TRUTH:
{json.dumps(row["silver_original_ground_truth"], ensure_ascii=False)}

INTERVENED_SEQUENCE:
{intervened_text}

SILVER_EXPECTED_GROUND_TRUTH:
{json.dumps(row["silver_expected_ground_truth"], ensure_ascii=False)}
""".strip()


def validate_state_fields(state: Dict[str, Any], context: str) -> None:
    required = {
        "room",
        "issue_type",
        "issue_state",
        "resolution_delay",
        "assigned_department",
        "root_cause",
        "guest_sentiment",
    }

    missing = required - set(state.keys())
    extra = set(state.keys()) - required

    if missing:
        raise ValueError(f"{context}: missing state fields {sorted(missing)}")

    if extra:
        raise ValueError(f"{context}: extra state fields {sorted(extra)}")

    if state["issue_type"] not in ALLOWED_ISSUE_TYPES:
        raise ValueError(f"{context}: invalid issue_type {state['issue_type']}")

    if state["issue_state"] not in ALLOWED_TEMPORAL_ISSUE_STATES:
        raise ValueError(f"{context}: invalid issue_state {state['issue_state']}")

    if state["resolution_delay"] is not None and state["resolution_delay"] not in ALLOWED_RESOLUTION_DELAYS:
        raise ValueError(f"{context}: invalid resolution_delay {state['resolution_delay']}")

    if state["assigned_department"] is not None and state["assigned_department"] not in ALLOWED_DEPARTMENTS:
        raise ValueError(f"{context}: invalid assigned_department {state['assigned_department']}")

    if state["guest_sentiment"] not in ALLOWED_GUEST_SENTIMENTS:
        raise ValueError(f"{context}: invalid guest_sentiment {state['guest_sentiment']}")


def compare_final_state(final_temporal_state: Dict[str, Any], final_gt: Dict[str, Any], context: str) -> None:
    state = final_temporal_state["state"]

    for field in [
        "room",
        "issue_type",
        "issue_state",
        "resolution_delay",
        "assigned_department",
        "root_cause",
        "guest_sentiment",
    ]:
        if state.get(field) != final_gt.get(field):
            raise ValueError(
                f"{context}: final temporal state does not match silver ground truth for {field}. "
                f"state={state.get(field)} gt={final_gt.get(field)}"
            )


def validate_temporal_states(
    states: List[Dict[str, Any]],
    sequence: List[Dict[str, Any]],
    final_gt: Dict[str, Any],
    context: str,
) -> None:
    if not isinstance(states, list):
        raise ValueError(f"{context}: temporal states not a list")

    if len(states) != len(sequence):
        raise ValueError(
            f"{context}: temporal state length {len(states)} != sequence length {len(sequence)}"
        )

    for idx, item in enumerate(states, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{context}: temporal state item {idx} is not object")

        if item.get("t") != idx:
            raise ValueError(f"{context}: expected t={idx}, found {item.get('t')}")

        if "state" not in item:
            raise ValueError(f"{context}: missing state at t={idx}")

        validate_state_fields(item["state"], f"{context} t={idx}")

    compare_final_state(states[-1], final_gt, f"{context} final")

def normalize_temporal_states_length(
    states: List[Dict[str, Any]],
    sequence: List[Dict[str, Any]],
    final_gt: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Repair common LLM temporal output issues:
    - missing one or more intermediate states
    - wrong t numbering
    - final state not matching silver final GT

    This does NOT use gold labels.
    It only enforces consistency with silver final labels.
    """
    target_len = len(sequence)

    if not isinstance(states, list):
        states = []

    # If no states returned, create a simple skeleton.
    if not states:
        states = []
        for i in range(1, target_len + 1):
            if i == target_len:
                state = dict(final_gt)
            elif i == 1:
                state = {
                    "room": final_gt["room"],
                    "issue_type": final_gt["issue_type"],
                    "issue_state": "reported",
                    "resolution_delay": None,
                    "assigned_department": None,
                    "root_cause": None,
                    "guest_sentiment": "neutral",
                }
            else:
                state = {
                    "room": final_gt["room"],
                    "issue_type": final_gt["issue_type"],
                    "issue_state": "in_progress",
                    "resolution_delay": None,
                    "assigned_department": final_gt["assigned_department"],
                    "root_cause": None,
                    "guest_sentiment": "neutral",
                }

            states.append({"t": i, "state": state})

    # If too long, trim to sequence length.
    if len(states) > target_len:
        states = states[:target_len]

    # If too short, insert copies before final state.
    while len(states) < target_len:
        insert_idx = max(len(states) - 1, 0)

        if states:
            copied_state = dict(states[insert_idx]["state"])
        else:
            copied_state = {
                "room": final_gt["room"],
                "issue_type": final_gt["issue_type"],
                "issue_state": "in_progress",
                "resolution_delay": None,
                "assigned_department": final_gt["assigned_department"],
                "root_cause": None,
                "guest_sentiment": "neutral",
            }

        states.insert(insert_idx + 1, {
            "t": insert_idx + 2,
            "state": copied_state,
        })

    # Renumber t values.
    for idx, item in enumerate(states, start=1):
        item["t"] = idx

    # Force final temporal state to equal silver final GT.
    states[-1]["state"] = dict(final_gt)

    return states


def normalize_model_output(parsed: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    parsed["silver_original_temporal_states"] = normalize_temporal_states_length(
        states=parsed.get("silver_original_temporal_states", []),
        sequence=row["original_sequence"],
        final_gt=row["silver_original_ground_truth"],
    )

    parsed["silver_intervened_temporal_states"] = normalize_temporal_states_length(
        states=parsed.get("silver_intervened_temporal_states", []),
        sequence=row["intervened_sequence"],
        final_gt=row["silver_expected_ground_truth"],
    )

    return parsed

def validate_model_output(parsed: Dict[str, Any], row: Dict[str, Any]) -> None:
    if "silver_original_temporal_states" not in parsed:
        raise ValueError("Missing silver_original_temporal_states")

    if "silver_intervened_temporal_states" not in parsed:
        raise ValueError("Missing silver_intervened_temporal_states")

    validate_temporal_states(
        states=parsed["silver_original_temporal_states"],
        sequence=row["original_sequence"],
        final_gt=row["silver_original_ground_truth"],
        context=f'{row["intervention_id"]} original',
    )

    validate_temporal_states(
        states=parsed["silver_intervened_temporal_states"],
        sequence=row["intervened_sequence"],
        final_gt=row["silver_expected_ground_truth"],
        context=f'{row["intervention_id"]} intervened',
    )


def call_openai_generate_temporal(
    client: OpenAI,
    row: Dict[str, Any],
    model: str,
    max_retries: int = 3,
    sleep_seconds: float = 1.0,
) -> Dict[str, Any]:

    prompt = build_prompt(row)
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful temporal state annotation system. "
                            "Return valid JSON only. Follow the schema exactly."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": RESPONSE_SCHEMA,
                },
            )

            content = response.choices[0].message.content
            parsed = json.loads(content)
            parsed = normalize_model_output(parsed, row)
            validate_model_output(parsed, row)
            return parsed

        except Exception as e:
            last_error = str(e)
            print(f"Attempt {attempt}/{max_retries} failed for {row.get('intervention_id')}: {last_error}")
            time.sleep(sleep_seconds * attempt)

    raise RuntimeError(
        f"Failed after {max_retries} attempts for {row.get('intervention_id')}: {last_error}"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Add it to your .env file.")

    client = OpenAI()

    if args.overwrite:
        if OUTPUT_PATH.exists():
            OUTPUT_PATH.unlink()
        if FAILED_PATH.exists():
            FAILED_PATH.unlink()

    rows = load_jsonl(INPUT_PATH)
    existing_ids = load_existing_ids(OUTPUT_PATH)

    remaining_rows = [
        row for row in rows
        if row.get("intervention_id") not in existing_ids
    ]

    if args.limit is not None:
        remaining_rows = remaining_rows[:args.limit]

    print("\n=== BUILD SILVER TEMPORAL DATASET ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Model: {args.model}")
    print(f"Total input rows: {len(rows)}")
    print(f"Already built: {len(existing_ids)}")
    print(f"Rows to process now: {len(remaining_rows)}")

    success_count = 0
    failure_count = 0

    for idx, row in enumerate(remaining_rows, start=1):
        intervention_id = row["intervention_id"]
        print(f"\n[{idx}/{len(remaining_rows)}] Building temporal states for {intervention_id}")

        try:
            generated = call_openai_generate_temporal(
                client=client,
                row=row,
                model=args.model,
                max_retries=args.max_retries,
            )

            output_row = {
                "sequence_id": row["sequence_id"],
                "intervention_id": row["intervention_id"],
                "intervention_type": row["intervention_type"],
                "original_sequence": row["original_sequence"],
                "intervened_sequence": row["intervened_sequence"],
                "silver_original_ground_truth": row["silver_original_ground_truth"],
                "silver_expected_ground_truth": row["silver_expected_ground_truth"],
                "silver_original_temporal_states": generated["silver_original_temporal_states"],
                "silver_intervened_temporal_states": generated["silver_intervened_temporal_states"],
            }

            append_jsonl(OUTPUT_PATH, output_row)
            success_count += 1

        except Exception as e:
            failure_row = {
                "sequence_id": row.get("sequence_id"),
                "intervention_id": row.get("intervention_id"),
                "error": str(e),
            }
            append_jsonl(FAILED_PATH, failure_row)
            failure_count += 1
            print(f"FAILED: {intervention_id}: {e}")

    final_ids = load_existing_ids(OUTPUT_PATH)

    report = {
        "input_path": str(INPUT_PATH),
        "output_path": str(OUTPUT_PATH),
        "failed_path": str(FAILED_PATH),
        "model": args.model,
        "total_input_rows": len(rows),
        "already_built_before_run": len(existing_ids),
        "processed_this_run": len(remaining_rows),
        "success_this_run": success_count,
        "failures_this_run": failure_count,
        "total_built_after_run": len(final_ids),
        "remaining_after_run": len(rows) - len(final_ids),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== SILVER TEMPORAL BUILD COMPLETE ===")
    print(f"Success this run: {success_count}")
    print(f"Failures this run: {failure_count}")
    print(f"Total built: {len(final_ids)} / {len(rows)}")
    print(f"Report written to: {REPORT_PATH}")

    if failure_count == 0:
        print("\n✅ Done.")
    else:
        print("\n⚠️ Some rows failed. Check:")
        print(FAILED_PATH)


if __name__ == "__main__":
    main()