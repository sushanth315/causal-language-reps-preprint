#!/usr/bin/env python3

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI


INPUT_PATH = Path("data/processed/gold_temporal_prefixes.jsonl")
OUTPUT_PATH = Path("data/processed/gold_temporal_prefix_embeddings_text_embedding_3_large.jsonl")
REPORT_PATH = Path("outputs/validation/gold_temporal_prefix_embeddings_text_embedding_3_large_build_report.json")

MODEL = "text-embedding-3-large"
BATCH_SIZE = 64
SLEEP_SECONDS = 0.2


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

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


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def get_prefix_text(row: Dict[str, Any]) -> str:
    for key in ["prefix_text", "text", "sequence_text", "input_text"]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value

    prefix_events = row.get("prefix_events")
    if isinstance(prefix_events, list):
        texts = [
            event.get("text", "")
            for event in prefix_events
            if isinstance(event, dict) and isinstance(event.get("text"), str)
        ]
        if texts:
            return " ".join(texts)

    raise KeyError(f"Could not find prefix text. Keys: {sorted(row.keys())}")


def already_built_prefix_ids(path: Path) -> set:
    if not path.exists():
        return set()

    ids = set()

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            prefix_id = row.get("prefix_id")

            if prefix_id:
                ids.add(prefix_id)

    return ids


def main() -> None:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Check your .env file.")

    client = OpenAI()

    rows = read_jsonl(INPUT_PATH)
    built_ids = already_built_prefix_ids(OUTPUT_PATH)

    rows_to_build = [
        row for row in rows
        if row.get("prefix_id") not in built_ids
    ]

    print("\n=== BUILD GOLD TEMPORAL PREFIX EMBEDDINGS ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Model: {MODEL}")
    print(f"Input rows: {len(rows)}")
    print(f"Already built: {len(built_ids)}")
    print(f"Remaining: {len(rows_to_build)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_written = len(built_ids)

    with OUTPUT_PATH.open("a", encoding="utf-8") as out:
        for start in range(0, len(rows_to_build), BATCH_SIZE):
            batch = rows_to_build[start:start + BATCH_SIZE]
            texts = [get_prefix_text(row).replace("\n", " ") for row in batch]

            response = client.embeddings.create(
                model=MODEL,
                input=texts,
            )

            embeddings = [item.embedding for item in response.data]

            for row, embedding in zip(batch, embeddings):
                output_row = dict(row)
                output_row["embedding_model"] = MODEL
                output_row["embedding"] = embedding
                output_row["embedding_dim"] = len(embedding)

                out.write(json.dumps(output_row, ensure_ascii=False) + "\n")

            total_written += len(batch)

            print(f"Built {total_written}/{len(rows)}")
            time.sleep(SLEEP_SECONDS)

    final_rows = read_jsonl(OUTPUT_PATH)

    dim_counts = {}
    variant_counts = {}
    intervention_counts = {}

    for row in final_rows:
        dim = row.get("embedding_dim")
        dim_counts[str(dim)] = dim_counts.get(str(dim), 0) + 1

        variant = row.get("variant")
        variant_counts[variant] = variant_counts.get(variant, 0) + 1

        intervention_type = row.get("intervention_type")
        intervention_counts[intervention_type] = intervention_counts.get(intervention_type, 0) + 1

    report = {
        "input_path": str(INPUT_PATH),
        "output_path": str(OUTPUT_PATH),
        "model": MODEL,
        "expected_rows": len(rows),
        "final_rows": len(final_rows),
        "row_count_match": len(rows) == len(final_rows),
        "embedding_dim_counts": dim_counts,
        "variant_counts": variant_counts,
        "intervention_type_counts": intervention_counts,
    }

    write_json(REPORT_PATH, report)

    print("\n=== BUILD COMPLETE ===")
    print(f"Final rows: {len(final_rows)}")
    print(f"Row count match: {len(rows) == len(final_rows)}")
    print(f"Embedding dim counts: {dim_counts}")
    print(f"Report: {REPORT_PATH}")

    if len(rows) == len(final_rows):
        print("\n✅ PASSED: embeddings built successfully.")
    else:
        print("\n⚠️ WARNING: row count mismatch.")


if __name__ == "__main__":
    main()