#!/usr/bin/env python3

import json
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


GOLD_PREFIXES = Path("data/processed/gold_temporal_prefixes.jsonl")
SILVER_PREFIXES = Path("data/processed/silver_temporal_prefixes.jsonl")
RAW_SHIFT_ROWS = Path("outputs/evaluation/openai_3_small_check_temporal_shifts.jsonl")
RAW_ONSET_ROWS = Path("outputs/evaluation/openai_3_small_check_onset_rows.jsonl")
PROBED_PREFIX_STATES = Path("outputs/evaluation/probed_latent_oof_prefix_states.jsonl")

OUT_JSON = Path("outputs/evaluation/qualitative_examples_report.json")
OUT_MD = Path("outputs/evaluation/qualitative_examples.md")


FIELDS = [
    "room",
    "issue_type",
    "issue_state",
    "resolution_delay",
    "assigned_department",
    "root_cause",
    "guest_sentiment",
]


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


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def normalize_variant(value: Any) -> str:
    if value is None:
        return ""
    value = str(value).lower()
    if value in {"orig", "original_sequence", "original"}:
        return "original"
    if value in {"int", "intervened_sequence", "intervened"}:
        return "intervened"
    return value


def get_variant(row: Dict[str, Any]) -> str:
    for key in ["variant", "sequence_variant", "version"]:
        if key in row:
            return normalize_variant(row[key])

    prefix_id = str(row.get("prefix_id", ""))
    if "_original_" in prefix_id or prefix_id.endswith("_original"):
        return "original"
    if "_intervened_" in prefix_id or prefix_id.endswith("_intervened"):
        return "intervened"

    return ""


def get_t(row: Dict[str, Any]) -> Optional[int]:
    for key in ["t", "timestep", "prefix_t"]:
        if key in row and row[key] is not None:
            return int(row[key])
    return None


def get_state(row: Dict[str, Any]) -> Dict[str, Any]:
    if row is None:
        return {}

    # Gold prefix rows
    if isinstance(row.get("temporal_state"), dict):
        return row["temporal_state"]

    # Silver prefix rows
    if isinstance(row.get("silver_temporal_state"), dict):
        return row["silver_temporal_state"]

    # Probed OOF prefix rows
    if isinstance(row.get("probed_temporal_state"), dict):
        return row["probed_temporal_state"]

    # Optional fallback if we ever want true probe labels
    if isinstance(row.get("true_temporal_state"), dict):
        return row["true_temporal_state"]

    # Older/general fallbacks
    if isinstance(row.get("state"), dict):
        return row["state"]

    if isinstance(row.get("gold_state"), dict):
        return row["gold_state"]

    if isinstance(row.get("predicted_state"), dict):
        return row["predicted_state"]

    state = {}
    for field in FIELDS:
        if field in row:
            state[field] = row[field]

    return state


def get_text(row: Dict[str, Any]) -> str:
    for key in ["prefix_text", "text", "sequence_text", "chunk_text"]:
        if key in row and row[key]:
            return str(row[key])
    return ""


def get_prefix_key(row: Dict[str, Any]) -> Tuple[str, str, int]:
    intervention_id = str(row.get("intervention_id", ""))
    variant = get_variant(row)
    t = get_t(row)
    if t is None:
        raise ValueError(f"Could not find timestep in row keys: {sorted(row.keys())}")
    return intervention_id, variant, t


def index_prefix_rows(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    idx = {}
    for row in rows:
        try:
            key = get_prefix_key(row)
        except Exception:
            continue
        idx[key] = row
    return idx


def group_by_intervention(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped = defaultdict(list)
    for row in rows:
        intervention_id = str(row.get("intervention_id", ""))
        if intervention_id:
            grouped[intervention_id].append(row)
    return grouped


def state_diff(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    diff = {}
    for field in FIELDS:
        av = a.get(field)
        bv = b.get(field)
        if av != bv:
            diff[field] = {
                "original": av,
                "intervened": bv,
            }
    return diff


def state_constants(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    constants = {}
    for field in FIELDS:
        av = a.get(field)
        bv = b.get(field)
        if av == bv:
            constants[field] = av
    return constants


def get_metric(row: Dict[str, Any]) -> Optional[float]:
    for key in [
        "cosine_distance",
        "distance",
        "embedding_cosine_distance",
        "raw_cosine_distance",
    ]:
        if key in row and isinstance(row[key], (int, float)):
            return float(row[key])
    return None


def load_shift_timelines(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped = defaultdict(list)
    for row in rows:
        intervention_id = str(row.get("intervention_id", ""))
        if not intervention_id:
            continue
        grouped[intervention_id].append(row)

    for intervention_id in grouped:
        grouped[intervention_id] = sorted(
            grouped[intervention_id],
            key=lambda r: int(r.get("t", 0))
        )

    return grouped


def format_state_short(state: Dict[str, Any]) -> str:
    keep = [
        "room",
        "issue_type",
        "issue_state",
        "resolution_delay",
        "assigned_department",
        "guest_sentiment",
    ]
    parts = []
    for field in keep:
        if field in state:
            parts.append(f"{field}={state.get(field)}")
    return ", ".join(parts)


def format_diff(diff: Dict[str, Dict[str, Any]]) -> str:
    if not diff:
        return "No changed fields"

    parts = []
    for field, values in diff.items():
        parts.append(f"{field}: {values['original']} → {values['intervened']}")
    return "; ".join(parts)


def format_timeline(timeline: List[Dict[str, Any]]) -> str:
    parts = []
    for row in timeline:
        t = row.get("t")
        d = get_metric(row)
        if d is not None:
            parts.append(f"t{t}={d:.4f}")
    return ", ".join(parts)


def pick_issue_type_success(onset_rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    candidates = []
    for row in onset_rows:
        if row.get("intervention_type") != "issue_type_change":
            continue

        gold = row.get("gold_onset_t")
        model = row.get("model_onset_t")

        if gold is not None and model is not None and int(gold) == int(model):
            candidates.append(row)

    if not candidates:
        return None

    # Prefer clean exact examples with high peak shift.
    candidates.sort(key=lambda r: float(r.get("peak_shift", 0.0)), reverse=True)
    return candidates[0]


def pick_state_failure(onset_rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    candidates = []
    for row in onset_rows:
        if row.get("intervention_type") != "state_change":
            continue

        gold = row.get("gold_onset_t")
        model = row.get("model_onset_t")
        alignment = row.get("alignment")

        if gold is None:
            continue

        if alignment in {"missed", "late"}:
            candidates.append(row)

    if not candidates:
        return None

    # Prefer missed examples first, then large gold-onset error.
    def score(r):
        missed_bonus = 100 if r.get("alignment") == "missed" else 0
        error = r.get("onset_error_abs")
        if error is None:
            error = 10
        return missed_bonus + float(error)

    candidates.sort(key=score, reverse=True)
    return candidates[0]


def pick_event_removal_failure(onset_rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    candidates = []
    for row in onset_rows:
        if row.get("intervention_type") != "event_removal":
            continue

        gold = row.get("gold_onset_t")
        alignment = row.get("alignment")

        if gold is None:
            continue

        if alignment in {"missed", "late"}:
            candidates.append(row)

    if not candidates:
        return None

    def score(r):
        missed_bonus = 100 if r.get("alignment") == "missed" else 0
        error = r.get("onset_error_abs")
        if error is None:
            error = 10
        return missed_bonus + float(error)

    candidates.sort(key=score, reverse=True)
    return candidates[0]


def build_example(
    name: str,
    onset_row: Dict[str, Any],
    gold_idx: Dict[Tuple[str, str, int], Dict[str, Any]],
    silver_idx: Dict[Tuple[str, str, int], Dict[str, Any]],
    probed_idx: Dict[Tuple[str, str, int], Dict[str, Any]],
    shift_timelines: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    intervention_id = str(onset_row["intervention_id"])
    intervention_type = onset_row.get("intervention_type")
    gold_onset_t = onset_row.get("gold_onset_t")
    model_onset_t = onset_row.get("model_onset_t")

    if gold_onset_t is None:
        raise ValueError(f"Example {intervention_id} has no gold onset.")

    t = int(gold_onset_t)

    gold_orig_row = gold_idx.get((intervention_id, "original", t))
    gold_int_row = gold_idx.get((intervention_id, "intervened", t))

    silver_orig_row = silver_idx.get((intervention_id, "original", t))
    silver_int_row = silver_idx.get((intervention_id, "intervened", t))

    probed_orig_row = probed_idx.get((intervention_id, "original", t))
    probed_int_row = probed_idx.get((intervention_id, "intervened", t))

    if gold_orig_row is None or gold_int_row is None:
        raise ValueError(f"Missing gold original/intervened rows for {intervention_id} at t={t}")

    gold_orig_state = get_state(gold_orig_row)
    gold_int_state = get_state(gold_int_row)

    silver_orig_state = get_state(silver_orig_row) if silver_orig_row else {}
    silver_int_state = get_state(silver_int_row) if silver_int_row else {}

    probed_orig_state = get_state(probed_orig_row) if probed_orig_row else {}
    probed_int_state = get_state(probed_int_row) if probed_int_row else {}

    timeline = shift_timelines.get(intervention_id, [])

    example = {
        "name": name,
        "sequence_id": onset_row.get("sequence_id"),
        "intervention_id": intervention_id,
        "intervention_type": intervention_type,
        "gold_onset_t": gold_onset_t,
        "raw_model_onset_t": model_onset_t,
        "raw_alignment": onset_row.get("alignment"),
        "gold_onset_shift": onset_row.get("gold_onset_shift"),
        "peak_t": onset_row.get("peak_t"),
        "peak_shift": onset_row.get("peak_shift"),
        "raw_shift_timeline": [
            {
                "t": row.get("t"),
                "cosine_distance": get_metric(row),
            }
            for row in timeline
        ],
        "gold_original_state_at_onset": gold_orig_state,
        "gold_intervened_state_at_onset": gold_int_state,
        "gold_changed_fields_at_onset": state_diff(gold_orig_state, gold_int_state),
        "gold_constant_fields_at_onset": state_constants(gold_orig_state, gold_int_state),
        "silver_original_state_at_onset": silver_orig_state,
        "silver_intervened_state_at_onset": silver_int_state,
        "silver_changed_fields_at_onset": state_diff(silver_orig_state, silver_int_state) if silver_orig_state and silver_int_state else {},
        "silver_constant_fields_at_onset": state_constants(silver_orig_state, silver_int_state) if silver_orig_state and silver_int_state else {},
        "probed_original_state_at_onset": probed_orig_state,
        "probed_intervened_state_at_onset": probed_int_state,
        "probed_changed_fields_at_onset": state_diff(probed_orig_state, probed_int_state) if probed_orig_state and probed_int_state else {},
        "probed_constant_fields_at_onset": state_constants(probed_orig_state, probed_int_state) if probed_orig_state and probed_int_state else {},
        "original_prefix_text_at_onset": get_text(gold_orig_row),
        "intervened_prefix_text_at_onset": get_text(gold_int_row),
    }

    return example


def make_markdown(examples: List[Dict[str, Any]]) -> str:
    lines = []
    lines.append("# Qualitative Examples")
    lines.append("")
    lines.append("These examples were selected automatically from the evaluation outputs.")
    lines.append("They compare gold states, silver states, probed latent states, and raw embedding shift behavior.")
    lines.append("")

    for ex in examples:
        lines.append(f"## {ex['name']}")
        lines.append("")
        lines.append(f"- **Intervention ID:** `{ex['intervention_id']}`")
        lines.append(f"- **Intervention type:** `{ex['intervention_type']}`")
        lines.append(f"- **Gold onset timestep:** `{ex['gold_onset_t']}`")
        lines.append(f"- **Raw latent onset timestep:** `{ex['raw_model_onset_t']}`")
        lines.append(f"- **Raw onset alignment:** `{ex['raw_alignment']}`")
        lines.append(f"- **Gold onset cosine shift:** `{ex.get('gold_onset_shift')}`")
        lines.append(f"- **Peak shift:** `{ex.get('peak_shift')}` at t=`{ex.get('peak_t')}`")
        lines.append("")
        lines.append("### Raw cosine shift timeline")
        lines.append("")
        timeline_text = ", ".join(
            f"t{row['t']}={row['cosine_distance']:.4f}"
            for row in ex["raw_shift_timeline"]
            if row["cosine_distance"] is not None
        )
        lines.append(timeline_text if timeline_text else "No timeline found.")
        lines.append("")

        lines.append("### Prefix text at gold onset")
        lines.append("")
        lines.append("**Original prefix:**")
        lines.append("")
        lines.append("> " + ex["original_prefix_text_at_onset"].replace("\n", " "))
        lines.append("")
        lines.append("**Intervened prefix:**")
        lines.append("")
        lines.append("> " + ex["intervened_prefix_text_at_onset"].replace("\n", " "))
        lines.append("")

        lines.append("### Gold state change at onset")
        lines.append("")
        lines.append(format_diff(ex["gold_changed_fields_at_onset"]))
        lines.append("")
        lines.append("Gold original state:")
        lines.append("")
        lines.append("`" + format_state_short(ex["gold_original_state_at_onset"]) + "`")
        lines.append("")
        lines.append("Gold intervened state:")
        lines.append("")
        lines.append("`" + format_state_short(ex["gold_intervened_state_at_onset"]) + "`")
        lines.append("")

        lines.append("### Silver state behavior at onset")
        lines.append("")
        lines.append("Silver changed fields:")
        lines.append("")
        lines.append(format_diff(ex["silver_changed_fields_at_onset"]))
        lines.append("")
        lines.append("Silver constants:")
        lines.append("")
        lines.append("`" + format_state_short(ex["silver_constant_fields_at_onset"]) + "`")
        lines.append("")

        lines.append("### Probed latent state behavior at onset")
        lines.append("")
        lines.append("Probed changed fields:")
        lines.append("")
        lines.append(format_diff(ex["probed_changed_fields_at_onset"]))
        lines.append("")
        lines.append("Probed constants:")
        lines.append("")
        lines.append("`" + format_state_short(ex["probed_constant_fields_at_onset"]) + "`")
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    print("\n=== SELECT QUALITATIVE EXAMPLES ===")

    print(f"Loading gold prefixes: {GOLD_PREFIXES}")
    gold_rows = read_jsonl(GOLD_PREFIXES)

    print(f"Loading silver prefixes: {SILVER_PREFIXES}")
    silver_rows = read_jsonl(SILVER_PREFIXES)

    print(f"Loading raw shift rows: {RAW_SHIFT_ROWS}")
    shift_rows = read_jsonl(RAW_SHIFT_ROWS)

    print(f"Loading raw onset rows: {RAW_ONSET_ROWS}")
    onset_rows = read_jsonl(RAW_ONSET_ROWS)

    print(f"Loading probed prefix states: {PROBED_PREFIX_STATES}")
    probed_rows = read_jsonl(PROBED_PREFIX_STATES)

    gold_idx = index_prefix_rows(gold_rows)
    silver_idx = index_prefix_rows(silver_rows)
    probed_idx = index_prefix_rows(probed_rows)
    shift_timelines = load_shift_timelines(shift_rows)

    print(f"Gold indexed prefix rows: {len(gold_idx)}")
    print(f"Silver indexed prefix rows: {len(silver_idx)}")
    print(f"Probed indexed prefix rows: {len(probed_idx)}")
    print(f"Raw onset rows: {len(onset_rows)}")

    selected = []

    issue = pick_issue_type_success(onset_rows)
    if issue:
        selected.append(("Example 1: issue-type change where raw onset succeeds", issue))

    state = pick_state_failure(onset_rows)
    if state:
        selected.append(("Example 2: state-change where raw onset misses or is late", state))

    event = pick_event_removal_failure(onset_rows)
    if event:
        selected.append(("Example 3: event-removal where raw onset misses or is late", event))

    examples = []

    for name, onset_row in selected:
        try:
            examples.append(
                build_example(
                    name=name,
                    onset_row=onset_row,
                    gold_idx=gold_idx,
                    silver_idx=silver_idx,
                    probed_idx=probed_idx,
                    shift_timelines=shift_timelines,
                )
            )
        except Exception as e:
            print(f"WARNING: Could not build {name}: {e}")

    report = {
        "num_examples": len(examples),
        "examples": examples,
        "input_files": {
            "gold_prefixes": str(GOLD_PREFIXES),
            "silver_prefixes": str(SILVER_PREFIXES),
            "raw_shift_rows": str(RAW_SHIFT_ROWS),
            "raw_onset_rows": str(RAW_ONSET_ROWS),
            "probed_prefix_states": str(PROBED_PREFIX_STATES),
        },
    }

    write_json(OUT_JSON, report)
    write_text(OUT_MD, make_markdown(examples))

    print("\n=== SELECTED EXAMPLES ===")
    for ex in examples:
        print()
        print(ex["name"])
        print(f"  intervention_id: {ex['intervention_id']}")
        print(f"  type: {ex['intervention_type']}")
        print(f"  gold onset: {ex['gold_onset_t']}")
        print(f"  raw onset: {ex['raw_model_onset_t']}")
        print(f"  raw alignment: {ex['raw_alignment']}")
        print(f"  gold changed fields: {format_diff(ex['gold_changed_fields_at_onset'])}")
        print(f"  probed changed fields: {format_diff(ex['probed_changed_fields_at_onset'])}")
        print(f"  silver constants: {format_state_short(ex['silver_constant_fields_at_onset'])}")

    print("\n=== OUTPUTS WRITTEN ===")
    print(f"JSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")
    print("\n✅ Qualitative example selection completed.")


if __name__ == "__main__":
    main()