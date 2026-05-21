#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple


GOLD_CANDIDATES = [
    Path("data/processed/gold_temporal_prefixes.jsonl"),
    Path("data/processed/temporal_prefixes.jsonl"),
]

SILVER_PATH = Path("data/processed/silver_temporal_prefixes.jsonl")


def pick_gold_path() -> Path:
    for path in GOLD_CANDIDATES:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find gold prefix file. Checked: "
        + ", ".join(str(p) for p in GOLD_CANDIDATES)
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


def key(row: Dict[str, Any]) -> Tuple[str, str, int]:
    return (
        row["intervention_id"],
        row["variant"],
        int(row["t"]),
    )


def index_rows(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    return {key(row): row for row in rows}


def main() -> None:
    gold_path = pick_gold_path()

    gold_rows = read_jsonl(gold_path)
    silver_rows = read_jsonl(SILVER_PATH)

    gold_index = index_rows(gold_rows)
    silver_index = index_rows(silver_rows)

    shared_keys = sorted(set(gold_index.keys()) & set(silver_index.keys()))

    mismatches = []

    for k in shared_keys:
        gold_row = gold_index[k]
        silver_row = silver_index[k]

        gold_text = gold_row.get("prefix_text", "")
        silver_text = silver_row.get("prefix_text", "")

        if gold_text != silver_text:
            mismatches.append((k, gold_row, silver_row))

    print("\n=== PREFIX TEXT MISMATCH INSPECTION ===")
    print(f"Gold prefix file: {gold_path}")
    print(f"Silver prefix file: {SILVER_PATH}")
    print(f"Gold rows: {len(gold_rows)}")
    print(f"Silver rows: {len(silver_rows)}")
    print(f"Shared rows: {len(shared_keys)}")
    print(f"Prefix text mismatches: {len(mismatches)}")

    for i, (k, gold_row, silver_row) in enumerate(mismatches, start=1):
        print("\n" + "=" * 80)
        print(f"MISMATCH {i}")
        print("=" * 80)
        print(f"key: {k}")
        print(f"sequence_id: {gold_row.get('sequence_id')}")
        print(f"intervention_id: {gold_row.get('intervention_id')}")
        print(f"intervention_type: {gold_row.get('intervention_type')}")
        print(f"variant: {gold_row.get('variant')}")
        print(f"t: {gold_row.get('t')}")

        print("\n--- GOLD PREFIX TEXT ---")
        print(gold_row.get("prefix_text", ""))

        print("\n--- SILVER PREFIX TEXT ---")
        print(silver_row.get("prefix_text", ""))

        print("\n--- GOLD repr ---")
        print(repr(gold_row.get("prefix_text", "")))

        print("\n--- SILVER repr ---")
        print(repr(silver_row.get("prefix_text", "")))

    if len(mismatches) == 0:
        print("\n✅ No prefix text mismatches found.")
    else:
        print("\n⚠️ Inspect these mismatches before starting latent embeddings.")


if __name__ == "__main__":
    main()