import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Set

from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

INPUT_PATH = Path("data/processed/silver_intervention_input.jsonl")
OUTPUT_PATH = Path("data/processed/silver_intervention_dataset.jsonl")
FAILED_PATH = Path("outputs/validation/silver_intervention_extraction_failures.jsonl")
REPORT_PATH = Path("outputs/validation/silver_intervention_extraction_report.json")

DEFAULT_MODEL = os.getenv("SILVER_INTERVENTION_MODEL", "gpt-4o-mini")

ALLOWED_ISSUE_TYPES = [
    "air_conditioning",
    "wifi",
    "housekeeping_towel",
    "billing_refund",
    "noise_security",
]

ALLOWED_ISSUE_STATES = [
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
# JSON SCHEMA FOR STRICT MODEL OUTPUT
# --------------------------------------------------

GROUND_TRUTH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "room": {"type": "string"},
        "issue_type": {"type": "string", "enum": ALLOWED_ISSUE_TYPES},
        "issue_state": {"type": "string", "enum": ALLOWED_ISSUE_STATES},
        "resolution_delay": {"type": "string", "enum": ALLOWED_RESOLUTION_DELAYS},
        "assigned_department": {"type": "string", "enum": ALLOWED_DEPARTMENTS},
        "root_cause": {"type": "string"},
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

RESPONSE_SCHEMA = {
    "name": "silver_intervention_extraction",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "silver_original_ground_truth": GROUND_TRUTH_SCHEMA,
            "silver_expected_ground_truth": GROUND_TRUTH_SCHEMA,
        },
        "required": [
            "silver_original_ground_truth",
            "silver_expected_ground_truth",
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


def load_existing_ids(path: Path) -> Set[str]:
    existing_ids = set()

    if not path.exists():
        return existing_ids

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
                intervention_id = row.get("intervention_id")
                if intervention_id:
                    existing_ids.add(intervention_id)
            except json.JSONDecodeError:
                continue

    return existing_ids


def sequence_to_text(sequence: List[Dict[str, Any]]) -> str:
    lines = []
    for event in sequence:
        lines.append(f"t={event['t']}: {event['text']}")
    return "\n".join(lines)


def build_prompt(row: Dict[str, Any]) -> str:
    original_text = sequence_to_text(row["original_sequence"])
    intervened_text = sequence_to_text(row["intervened_sequence"])

    return f"""
You are extracting structured labels from hotel operational event sequences.

You will receive:
- sequence_id
- intervention_id
- intervention_type
- original_sequence
- intervened_sequence

Your task:
Extract the final structured state for BOTH the original sequence and the intervened sequence.

IMPORTANT:
You must infer labels ONLY from the text shown below.
You are NOT given any gold labels.
Do NOT assume labels from outside the text.

Allowed issue_type values:
- air_conditioning
- wifi
- housekeeping_towel
- billing_refund
- noise_security

Allowed issue_state values:
- resolved
- partially_resolved
- unresolved
- pending

Allowed resolution_delay values:
- on_time
- late
- delayed

Allowed assigned_department values:
- maintenance
- it_support
- housekeeping
- billing
- security

Allowed guest_sentiment values:
- satisfied
- neutral
- dissatisfied

Label rules:
- resolved = the issue is fully fixed.
- partially_resolved = the issue improves but remains incomplete.
- unresolved = the issue remains unfixed by the end.
- pending = future action, approval, vendor visit, investigation, replacement, or follow-up is still required.
- unresolved must use resolution_delay = delayed and guest_sentiment = dissatisfied.
- pending must use resolution_delay = delayed and guest_sentiment = dissatisfied.
- partially_resolved must not use guest_sentiment = satisfied.
- root_cause must be specific, lowercase snake_case.
- If no root cause is identified, use "unknown".
- assigned_department must match the issue type:
  - air_conditioning → maintenance
  - wifi → it_support
  - housekeeping_towel → housekeeping
  - billing_refund → billing
  - noise_security → security

Return only the structured labels required by the JSON schema.

sequence_id: {row["sequence_id"]}
intervention_id: {row["intervention_id"]}
intervention_type: {row["intervention_type"]}

ORIGINAL_SEQUENCE:
{original_text}

INTERVENED_SEQUENCE:
{intervened_text}
""".strip()


def validate_extraction(obj: Dict[str, Any]) -> None:
    for key in ["silver_original_ground_truth", "silver_expected_ground_truth"]:
        if key not in obj:
            raise ValueError(f"Missing key: {key}")

        gt = obj[key]

        required = {
            "room",
            "issue_type",
            "issue_state",
            "resolution_delay",
            "assigned_department",
            "root_cause",
            "guest_sentiment",
        }

        missing = required - set(gt.keys())
        extra = set(gt.keys()) - required

        if missing:
            raise ValueError(f"{key} missing fields: {sorted(missing)}")

        if extra:
            raise ValueError(f"{key} has extra fields: {sorted(extra)}")

        if gt["issue_type"] not in ALLOWED_ISSUE_TYPES:
            raise ValueError(f"{key} invalid issue_type: {gt['issue_type']}")

        if gt["issue_state"] not in ALLOWED_ISSUE_STATES:
            raise ValueError(f"{key} invalid issue_state: {gt['issue_state']}")

        if gt["resolution_delay"] not in ALLOWED_RESOLUTION_DELAYS:
            raise ValueError(f"{key} invalid resolution_delay: {gt['resolution_delay']}")

        if gt["assigned_department"] not in ALLOWED_DEPARTMENTS:
            raise ValueError(f"{key} invalid assigned_department: {gt['assigned_department']}")

        if gt["guest_sentiment"] not in ALLOWED_GUEST_SENTIMENTS:
            raise ValueError(f"{key} invalid guest_sentiment: {gt['guest_sentiment']}")

        if not isinstance(gt["root_cause"], str) or not gt["root_cause"].strip():
            raise ValueError(f"{key} invalid root_cause: {gt['root_cause']}")


def call_openai_extract(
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
                            "You are a careful information extraction system. "
                            "You must return valid JSON that exactly matches the schema."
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
            validate_extraction(parsed)
            return parsed

        except Exception as e:
            last_error = str(e)
            print(f"Attempt {attempt}/{max_retries} failed for {row.get('intervention_id')}: {last_error}")
            time.sleep(sleep_seconds * attempt)

    raise RuntimeError(
        f"Extraction failed for {row.get('intervention_id')} after {max_retries} attempts: {last_error}"
    )


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="Process only first N remaining rows.")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing output and start fresh.")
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

    print("\n=== SILVER INTERVENTION EXTRACTION ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Model: {args.model}")
    print(f"Total input rows: {len(rows)}")
    print(f"Already extracted: {len(existing_ids)}")
    print(f"Rows to process now: {len(remaining_rows)}")

    success_count = 0
    failure_count = 0

    for idx, row in enumerate(remaining_rows, start=1):
        intervention_id = row["intervention_id"]

        print(f"\n[{idx}/{len(remaining_rows)}] Extracting {intervention_id}")

        try:
            extracted = call_openai_extract(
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
                "silver_original_ground_truth": extracted["silver_original_ground_truth"],
                "silver_expected_ground_truth": extracted["silver_expected_ground_truth"],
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

    final_extracted_ids = load_existing_ids(OUTPUT_PATH)

    report = {
        "input_path": str(INPUT_PATH),
        "output_path": str(OUTPUT_PATH),
        "failed_path": str(FAILED_PATH),
        "model": args.model,
        "total_input_rows": len(rows),
        "already_extracted_before_run": len(existing_ids),
        "processed_this_run": len(remaining_rows),
        "success_this_run": success_count,
        "failures_this_run": failure_count,
        "total_extracted_after_run": len(final_extracted_ids),
        "remaining_after_run": len(rows) - len(final_extracted_ids),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXTRACTION COMPLETE ===")
    print(f"Success this run: {success_count}")
    print(f"Failures this run: {failure_count}")
    print(f"Total extracted: {len(final_extracted_ids)} / {len(rows)}")
    print(f"Report written to: {REPORT_PATH}")

    if failure_count == 0:
        print("\n✅ Done.")
    else:
        print("\n⚠️ Some rows failed. Check:")
        print(FAILED_PATH)


if __name__ == "__main__":
    main()