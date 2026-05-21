#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer


INPUT_PATH = Path("data/processed/gold_temporal_prefixes.jsonl")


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
        texts = []

        for event in prefix_events:
            if isinstance(event, dict) and isinstance(event.get("text"), str):
                texts.append(event["text"])

        if texts:
            return " ".join(texts)

    raise KeyError(
        "Could not find prefix text in row. "
        f"Available keys: {sorted(row.keys())}"
    )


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


def model_name_to_safe_name(model_name: str) -> str:
    return (
        model_name
        .replace("/", "_")
        .replace("-", "_")
        .replace(".", "_")
        .lower()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Short output name. Example: all_minilm_l6_v2",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional device, e.g. cpu, cuda, mps. Leave empty for auto.",
    )

    args = parser.parse_args()

    model_name = args.model
    safe_name = args.name or model_name_to_safe_name(model_name)

    output_path = Path(f"data/processed/gold_temporal_prefix_embeddings_{safe_name}.jsonl")
    report_path = Path(f"outputs/validation/gold_temporal_prefix_embeddings_{safe_name}_build_report.json")

    rows = read_jsonl(INPUT_PATH)
    built_ids = already_built_prefix_ids(output_path)

    rows_to_build = [
        row for row in rows
        if row.get("prefix_id") not in built_ids
    ]

    print("\n=== BUILD SENTENCE-TRANSFORMER TEMPORAL PREFIX EMBEDDINGS ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Output: {output_path}")
    print(f"Model: {model_name}")
    print(f"Short name: {safe_name}")
    print(f"Input rows: {len(rows)}")
    print(f"Already built: {len(built_ids)}")
    print(f"Remaining: {len(rows_to_build)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device or 'auto'}")

    if args.device:
        model = SentenceTransformer(model_name, device=args.device)
    else:
        model = SentenceTransformer(model_name)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_written = len(built_ids)

    with output_path.open("a", encoding="utf-8") as out:
        for start in range(0, len(rows_to_build), args.batch_size):
            batch = rows_to_build[start:start + args.batch_size]

            texts = [
                get_prefix_text(row).replace("\n", " ")
                for row in batch
            ]

            embeddings = model.encode(
                texts,
                batch_size=args.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            for row, embedding in zip(batch, embeddings):
                output_row = dict(row)
                output_row["embedding_model"] = model_name
                output_row["embedding_model_short_name"] = safe_name
                output_row["embedding"] = embedding.astype(float).tolist()
                output_row["embedding_dim"] = int(len(embedding))

                out.write(json.dumps(output_row, ensure_ascii=False) + "\n")

            total_written += len(batch)
            print(f"Built {total_written}/{len(rows)}")

    final_rows = read_jsonl(output_path)

    dim_counts = {}
    variant_counts = {}
    intervention_counts = {}

    for row in final_rows:
        dim = str(row.get("embedding_dim"))
        dim_counts[dim] = dim_counts.get(dim, 0) + 1

        variant = row.get("variant")
        variant_counts[variant] = variant_counts.get(variant, 0) + 1

        intervention_type = row.get("intervention_type")
        intervention_counts[intervention_type] = intervention_counts.get(intervention_type, 0) + 1

    report = {
        "input_path": str(INPUT_PATH),
        "output_path": str(output_path),
        "model": model_name,
        "safe_name": safe_name,
        "expected_rows": len(rows),
        "final_rows": len(final_rows),
        "row_count_match": len(rows) == len(final_rows),
        "embedding_dim_counts": dim_counts,
        "variant_counts": variant_counts,
        "intervention_type_counts": intervention_counts,
        "normalized_embeddings": True,
    }

    write_json(report_path, report)

    print("\n=== BUILD COMPLETE ===")
    print(f"Final rows: {len(final_rows)}")
    print(f"Row count match: {len(rows) == len(final_rows)}")
    print(f"Embedding dim counts: {dim_counts}")
    print(f"Report: {report_path}")

    if len(rows) == len(final_rows):
        print("\n✅ PASSED: sentence-transformer embeddings built successfully.")
    else:
        print("\n⚠️ WARNING: row count mismatch.")


if __name__ == "__main__":
    main()