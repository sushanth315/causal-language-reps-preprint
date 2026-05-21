#!/usr/bin/env python3

import json
import math
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, pstdev
from typing import Any, Dict, List, Tuple, Optional


EMBEDDINGS_PATH = Path("data/processed/gold_temporal_prefix_embeddings.jsonl")

OUTPUT_ROWS_PATH = Path("outputs/evaluation/latent_temporal_shifts.jsonl")
REPORT_PATH = Path("outputs/evaluation/latent_temporal_shift_report.json")

STATE_FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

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


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def cosine_similarity(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) != len(b):
        return None

    na = norm(a)
    nb = norm(b)

    if na == 0 or nb == 0:
        return None

    return dot(a, b) / (na * nb)


def cosine_distance(a: List[float], b: List[float]) -> Optional[float]:
    sim = cosine_similarity(a, b)

    if sim is None:
        return None

    return 1.0 - sim


def l2_distance(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) != len(b):
        return None

    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if not clean:
        return None

    return mean(clean)


def safe_std(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]

    if len(clean) <= 1:
        return 0.0 if len(clean) == 1 else None

    return pstdev(clean)


def summarize(values: List[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [v for v in values if v is not None]

    if not clean:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }

    return {
        "count": len(clean),
        "mean": mean(clean),
        "std": pstdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
    }


def prefix_key(row: Dict[str, Any]) -> Tuple[str, str, int]:
    return (
        row["intervention_id"],
        row["variant"],
        int(row["t"]),
    )


def index_embeddings(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}

    for row in rows:
        key = prefix_key(row)

        if key in index:
            raise ValueError(f"Duplicate embedding key found: {key}")

        index[key] = row

    return index


def changed_fields_from_temporal_states(
    original_state: Dict[str, Any],
    intervened_state: Dict[str, Any],
) -> List[str]:
    changed = []

    for field in STATE_FIELDS:
        if original_state.get(field) != intervened_state.get(field):
            changed.append(field)

    return changed


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    state = row.get("temporal_state")

    if isinstance(state, dict):
        return state

    return {}


def analyze() -> Dict[str, Any]:
    rows = read_jsonl(EMBEDDINGS_PATH)
    index = index_embeddings(rows)

    original_keys = [
        key for key in index.keys()
        if key[1] == "original"
    ]

    shift_rows = []

    missing_intervened_pairs = []
    embedding_dim_mismatches = []

    for original_key in sorted(original_keys):
        intervention_id, _, t = original_key
        intervened_key = (intervention_id, "intervened", t)

        if intervened_key not in index:
            missing_intervened_pairs.append({
                "intervention_id": intervention_id,
                "t": t,
                "missing_key": str(intervened_key),
            })
            continue

        original_row = index[original_key]
        intervened_row = index[intervened_key]

        original_embedding = original_row.get("embedding")
        intervened_embedding = intervened_row.get("embedding")

        if not isinstance(original_embedding, list) or not isinstance(intervened_embedding, list):
            raise ValueError(f"Invalid embedding for intervention_id={intervention_id}, t={t}")

        if len(original_embedding) != len(intervened_embedding):
            embedding_dim_mismatches.append({
                "intervention_id": intervention_id,
                "t": t,
                "original_dim": len(original_embedding),
                "intervened_dim": len(intervened_embedding),
            })
            continue

        cos_dist = cosine_distance(original_embedding, intervened_embedding)
        l2_dist = l2_distance(original_embedding, intervened_embedding)

        original_state = get_state(original_row)
        intervened_state = get_state(intervened_row)
        changed_fields = changed_fields_from_temporal_states(original_state, intervened_state)

        shift_row = {
            "sequence_id": original_row.get("sequence_id"),
            "intervention_id": intervention_id,
            "intervention_type": original_row.get("intervention_type"),
            "t": t,
            "num_events_in_prefix": original_row.get("num_events_in_prefix"),
            "original_total_events": original_row.get("total_events"),
            "intervened_total_events": intervened_row.get("total_events"),
            "embedding_model": original_row.get("embedding_model"),
            "embedding_dim": len(original_embedding),
            "cosine_distance": cos_dist,
            "cosine_similarity": None if cos_dist is None else 1.0 - cos_dist,
            "l2_distance": l2_dist,
            "gold_changed_fields_at_t": changed_fields,
            "num_gold_changed_fields_at_t": len(changed_fields),
            "original_prefix_text": original_row.get("prefix_text"),
            "intervened_prefix_text": intervened_row.get("prefix_text"),
            "original_temporal_state": original_state,
            "intervened_temporal_state": intervened_state,
        }

        shift_rows.append(shift_row)

    by_intervention_type = defaultdict(list)
    by_timestep = defaultdict(list)
    by_num_changed_fields = defaultdict(list)

    for row in shift_rows:
        by_intervention_type[row["intervention_type"]].append(row["cosine_distance"])
        by_timestep[str(row["t"])].append(row["cosine_distance"])
        by_num_changed_fields[str(row["num_gold_changed_fields_at_t"])].append(row["cosine_distance"])

    report = {
        "embeddings_path": str(EMBEDDINGS_PATH),
        "output_rows_path": str(OUTPUT_ROWS_PATH),
        "input_embedding_rows": len(rows),
        "shift_rows": len(shift_rows),
        "missing_intervened_pairs_count": len(missing_intervened_pairs),
        "missing_intervened_pairs_first_25": missing_intervened_pairs[:25],
        "embedding_dim_mismatches_count": len(embedding_dim_mismatches),
        "embedding_dim_mismatches_first_25": embedding_dim_mismatches[:25],
        "overall": {
            "cosine_distance": summarize([r["cosine_distance"] for r in shift_rows]),
            "l2_distance": summarize([r["l2_distance"] for r in shift_rows]),
        },
        "by_intervention_type": {
            intervention_type: summarize(values)
            for intervention_type, values in sorted(by_intervention_type.items())
        },
        "by_timestep": {
            t: summarize(values)
            for t, values in sorted(by_timestep.items(), key=lambda x: int(x[0]))
        },
        "by_num_gold_changed_fields_at_t": {
            n: summarize(values)
            for n, values in sorted(by_num_changed_fields.items(), key=lambda x: int(x[0]))
        },
        "intervention_type_counts": dict(Counter(r["intervention_type"] for r in shift_rows)),
        "timestep_counts": dict(Counter(str(r["t"]) for r in shift_rows)),
    }

    write_jsonl(OUTPUT_ROWS_PATH, shift_rows)
    write_json(REPORT_PATH, report)

    return report


def print_summary_block(title: str, summary_dict: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===")

    for key, stats in summary_dict.items():
        if not isinstance(stats, dict):
            continue

        mean_value = stats.get("mean")
        std_value = stats.get("std")
        min_value = stats.get("min")
        max_value = stats.get("max")
        count = stats.get("count")

        if mean_value is None:
            print(f"{key}: count={count}, mean=None")
        else:
            print(
                f"{key}: count={count}, "
                f"mean={mean_value:.6f}, "
                f"std={std_value:.6f}, "
                f"min={min_value:.6f}, "
                f"max={max_value:.6f}"
            )


def main() -> None:
    report = analyze()

    print("\n=== LATENT TEMPORAL SHIFT ANALYSIS ===")
    print(f"Embeddings: {EMBEDDINGS_PATH}")
    print(f"Input embedding rows: {report['input_embedding_rows']}")
    print(f"Shift rows written: {report['shift_rows']}")
    print(f"Missing intervened pairs: {report['missing_intervened_pairs_count']}")
    print(f"Embedding dim mismatches: {report['embedding_dim_mismatches_count']}")

    print("\n=== OVERALL COSINE DISTANCE ===")
    overall_cos = report["overall"]["cosine_distance"]
    print(
        f"count={overall_cos['count']}, "
        f"mean={overall_cos['mean']:.6f}, "
        f"std={overall_cos['std']:.6f}, "
        f"min={overall_cos['min']:.6f}, "
        f"max={overall_cos['max']:.6f}"
    )

    print_summary_block("COSINE DISTANCE BY INTERVENTION TYPE", report["by_intervention_type"])
    print_summary_block("COSINE DISTANCE BY TIMESTEP", report["by_timestep"])
    print_summary_block("COSINE DISTANCE BY NUMBER OF GOLD CHANGED FIELDS", report["by_num_gold_changed_fields_at_t"])

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"Shift rows: {OUTPUT_ROWS_PATH}")
    print(f"Report: {REPORT_PATH}")

    if (
        report["missing_intervened_pairs_count"] == 0
        and report["embedding_dim_mismatches_count"] == 0
    ):
        print("\n✅ Latent temporal shift analysis completed cleanly.")
    else:
        print("\n⚠️ Analysis completed, but inspect missing pairs or embedding mismatches.")


if __name__ == "__main__":
    main()