#!/usr/bin/env python3

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List
from collections import Counter

from dotenv import load_dotenv

# Load OPENAI_API_KEY and optional config from .env
load_dotenv()


# Preferred current path from your latest run.
PRIMARY_PREFIX_PATH = Path("data/processed/gold_temporal_prefixes.jsonl")

# Fallback older name from earlier pipeline notes.
FALLBACK_PREFIX_PATH = Path("data/processed/temporal_prefixes.jsonl")

OUTPUT_PATH = Path("data/processed/gold_temporal_prefix_embeddings.jsonl")
REPORT_PATH = Path("outputs/validation/gold_temporal_prefix_embeddings_build_report.json")

DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "100"))
MAX_RETRIES = int(os.getenv("EMBEDDING_MAX_RETRIES", "5"))
SLEEP_BASE_SECONDS = float(os.getenv("EMBEDDING_RETRY_SLEEP_BASE", "2.0"))

REQUIRED_PREFIX_FIELDS = [
    "prefix_id",
    "sequence_id",
    "intervention_id",
    "intervention_type",
    "variant",
    "t",
    "num_events_in_prefix",
    "total_events",
    "prefix_text",
]


def resolve_input_path() -> Path:
    if PRIMARY_PREFIX_PATH.exists():
        return PRIMARY_PREFIX_PATH

    if FALLBACK_PREFIX_PATH.exists():
        return FALLBACK_PREFIX_PATH

    raise FileNotFoundError(
        f"Could not find either {PRIMARY_PREFIX_PATH} or {FALLBACK_PREFIX_PATH}"
    )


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
                raise ValueError(f"JSON error in {path} line {line_num}: {e}")

    return rows


def append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def validate_prefix_rows(rows: List[Dict[str, Any]]) -> List[str]:
    errors = []
    seen_prefix_ids = set()

    for idx, row in enumerate(rows, start=1):
        for field in REQUIRED_PREFIX_FIELDS:
            if field not in row:
                errors.append(f"line {idx}: missing required field `{field}`")

        prefix_id = row.get("prefix_id")

        if prefix_id in seen_prefix_ids:
            errors.append(f"line {idx}: duplicate prefix_id `{prefix_id}`")
        else:
            seen_prefix_ids.add(prefix_id)

        prefix_text = row.get("prefix_text")

        if not isinstance(prefix_text, str) or not prefix_text.strip():
            errors.append(f"line {idx}: empty or invalid prefix_text")

    return errors


def load_existing_embeddings(path: Path, model: str) -> Dict[str, Dict[str, Any]]:
    """
    Enables resume if the script stops halfway.

    Only reuses rows generated with the same embedding model.
    """
    existing = {}

    if not path.exists():
        return existing

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            prefix_id = row.get("prefix_id")
            row_model = row.get("embedding_model")
            embedding = row.get("embedding")

            if (
                isinstance(prefix_id, str)
                and row_model == model
                and isinstance(embedding, list)
                and len(embedding) > 0
            ):
                existing[prefix_id] = row

    return existing


def make_output_row(
    prefix_row: Dict[str, Any],
    embedding: List[float],
    model: str,
) -> Dict[str, Any]:
    """
    Important:
    Only prefix_text is sent to the embedding model.
    Labels/states are carried only as metadata for later evaluation.
    """
    output = {
        "prefix_id": prefix_row["prefix_id"],
        "sequence_id": prefix_row["sequence_id"],
        "intervention_id": prefix_row["intervention_id"],
        "intervention_type": prefix_row["intervention_type"],
        "variant": prefix_row["variant"],
        "t": prefix_row["t"],
        "num_events_in_prefix": prefix_row["num_events_in_prefix"],
        "total_events": prefix_row["total_events"],
        "prefix_text": prefix_row["prefix_text"],
        "embedding_model": model,
        "embedding_dim": len(embedding),
        "embedding": embedding,
    }

    # Keep useful labels/metadata for downstream evaluation.
    # These are NOT sent to the embedding model.
    optional_fields = [
        "temporal_state",
        "final_ground_truth",
        "direct_target_variables",
        "expected_downstream_variables",
        "should_remain_constant",
    ]

    for field in optional_fields:
        if field in prefix_row:
            output[field] = prefix_row[field]

    return output


def chunks(items: List[Dict[str, Any]], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield i, items[i:i + batch_size]


def get_client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError(
            "Could not import OpenAI client. Install it with: pip install openai"
        ) from e

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Make sure your .env file contains:\n"
            "OPENAI_API_KEY=your_key_here"
        )

    return OpenAI()


def embed_batch_with_retries(client, texts: List[str], model: str) -> List[List[float]]:
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.embeddings.create(
                model=model,
                input=texts,
            )

            # OpenAI returns embeddings in the same order as input.
            return [item.embedding for item in response.data]

        except Exception as e:
            last_error = e

            if attempt == MAX_RETRIES:
                break

            sleep_for = SLEEP_BASE_SECONDS * attempt
            print(
                f"Embedding batch failed on attempt {attempt}/{MAX_RETRIES}: {e}. "
                f"Retrying after {sleep_for:.1f}s..."
            )
            time.sleep(sleep_for)

    raise RuntimeError(f"Embedding batch failed after {MAX_RETRIES} attempts: {last_error}")


def build_embeddings() -> Dict[str, Any]:
    input_path = resolve_input_path()
    prefix_rows = read_jsonl(input_path)

    validation_errors = validate_prefix_rows(prefix_rows)

    if validation_errors:
        report = {
            "input_path": str(input_path),
            "output_path": str(OUTPUT_PATH),
            "embedding_model": DEFAULT_MODEL,
            "input_rows": len(prefix_rows),
            "validation_errors": validation_errors[:100],
            "num_validation_errors": len(validation_errors),
            "status": "failed_validation",
        }
        write_json(REPORT_PATH, report)

        raise ValueError(
            f"Prefix validation failed with {len(validation_errors)} errors. "
            f"See {REPORT_PATH}"
        )

    existing = load_existing_embeddings(OUTPUT_PATH, DEFAULT_MODEL)
    existing_prefix_ids = set(existing.keys())

    rows_to_embed = [
        row for row in prefix_rows
        if row["prefix_id"] not in existing_prefix_ids
    ]

    client = get_client()

    embedded_this_run = 0

    print("\n=== GOLD TEMPORAL PREFIX EMBEDDING BUILD ===")
    print(f"Input: {input_path}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Model: {DEFAULT_MODEL}")
    print(f"Input rows: {len(prefix_rows)}")
    print(f"Existing reusable embeddings: {len(existing)}")
    print(f"Rows left to embed: {len(rows_to_embed)}")
    print(f"Batch size: {BATCH_SIZE}")

    for start_idx, batch_rows in chunks(rows_to_embed, BATCH_SIZE):
        texts = [row["prefix_text"] for row in batch_rows]

        embeddings = embed_batch_with_retries(
            client=client,
            texts=texts,
            model=DEFAULT_MODEL,
        )

        if len(embeddings) != len(batch_rows):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(embeddings)}, expected {len(batch_rows)}"
            )

        output_rows = []

        for prefix_row, embedding in zip(batch_rows, embeddings):
            output_row = make_output_row(
                prefix_row=prefix_row,
                embedding=embedding,
                model=DEFAULT_MODEL,
            )

            output_rows.append(output_row)
            embedded_this_run += 1

        append_jsonl(OUTPUT_PATH, output_rows)

        total_done = len(existing) + embedded_this_run

        print(
            f"Embedded {total_done}/{len(prefix_rows)} "
            f"({embedded_this_run} this run)"
        )

    # Reload final output to validate total.
    final_existing = load_existing_embeddings(OUTPUT_PATH, DEFAULT_MODEL)
    final_rows = list(final_existing.values())

    final_variant_counts = Counter(row["variant"] for row in final_rows)
    final_intervention_type_counts = Counter(row["intervention_type"] for row in final_rows)
    final_embedding_dim_counts = Counter(row["embedding_dim"] for row in final_rows)

    expected_prefix_ids = {row["prefix_id"] for row in prefix_rows}
    final_prefix_ids = set(final_existing.keys())

    missing_prefix_ids = sorted(expected_prefix_ids - final_prefix_ids)
    extra_prefix_ids = sorted(final_prefix_ids - expected_prefix_ids)

    report = {
        "input_path": str(input_path),
        "output_path": str(OUTPUT_PATH),
        "embedding_model": DEFAULT_MODEL,
        "input_rows": len(prefix_rows),
        "existing_reusable_embeddings_before_run": len(existing),
        "embedded_this_run": embedded_this_run,
        "final_embedding_rows_for_model": len(final_existing),
        "expected_rows": len(prefix_rows),
        "row_count_match": len(final_existing) == len(prefix_rows),
        "missing_prefix_ids_count": len(missing_prefix_ids),
        "extra_prefix_ids_count": len(extra_prefix_ids),
        "missing_prefix_ids_first_25": missing_prefix_ids[:25],
        "extra_prefix_ids_first_25": extra_prefix_ids[:25],
        "final_variant_counts": dict(final_variant_counts),
        "final_intervention_type_counts": dict(final_intervention_type_counts),
        "final_embedding_dim_counts": dict(final_embedding_dim_counts),
        "status": (
            "passed"
            if len(final_existing) == len(prefix_rows) and not missing_prefix_ids
            else "failed"
        ),
    }

    write_json(REPORT_PATH, report)

    return report


def main() -> None:
    report = build_embeddings()

    print("\n=== GOLD TEMPORAL PREFIX EMBEDDING BUILD COMPLETE ===")
    print(f"Input: {report['input_path']}")
    print(f"Output: {report['output_path']}")
    print(f"Report: {REPORT_PATH}")
    print(f"Model: {report['embedding_model']}")
    print(f"Expected rows: {report['expected_rows']}")
    print(f"Final embedding rows: {report['final_embedding_rows_for_model']}")
    print(f"Row count match: {report['row_count_match']}")
    print(f"Missing prefix IDs: {report['missing_prefix_ids_count']}")
    print(f"Extra prefix IDs: {report['extra_prefix_ids_count']}")
    print(f"Embedding dim counts: {report['final_embedding_dim_counts']}")
    print(f"Variant counts: {report['final_variant_counts']}")
    print(f"Intervention type counts: {report['final_intervention_type_counts']}")

    if report["status"] == "passed":
        print("\n✅ PASSED: gold temporal prefix embeddings built successfully.")
    else:
        print("\n❌ FAILED: inspect the report before continuing.")


if __name__ == "__main__":
    main()