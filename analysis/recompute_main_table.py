"""Recompute every cell of main-paper Table 1 from the shipped run transcripts.

The table in the paper is typeset by hand, so this script also holds the shipped
values and prints a per-cell comparison: a reviewer sees agreement or
disagreement without transcribing anything. Definitions are the ones in
stebench.metrics.aggregate_metrics:

  call-level silent rate = #(silent_error among primitive_valid) / #(primitive_valid)
  episode success        = #(record.success) / #records

Hermes recovery cells use the matched rerun (evidence-hermes3-8b-*-a8a3bf) rather
than the earlier supp lane: the original arms came from different contexts and
fail the pairing gate, as the supplement explains.

Usage, from the package root:
  python3 analysis/recompute_main_table.py
  python3 analysis/recompute_main_table.py --root .
"""

import argparse
import json
import pathlib

# label, primitive lane, reject-only lane, TypedLedger lane, block
MODELS = [
    ("Qwen3.5-9B", "full-qwen35-9b-primitive", "full-qwen35-9b-reject-only",
     "full-qwen35-9b-typed-ledger", "core"),
    ("Ministral-3-14B", "full-ministral3-14b-primitive",
     "full-ministral3-14b-reject-only", "full-ministral3-14b-typed-ledger",
     "core"),
    ("OLMo-3-7B", "full-olmo3-7b-primitive", "full-olmo3-7b-reject-only.v2",
     "full-olmo3-7b-typed-ledger.v2", "core"),
    ("Gemma-4-12B", "supp-gemma4-12b-primitive", "supp-gemma4-12b-reject-only",
     "supp-gemma4-12b-typed-ledger", "post-hoc"),
    ("Hermes-3-8B", "supp-hermes3-8b-primitive",
     "evidence-hermes3-8b-reject-only-a8a3bf",
     "evidence-hermes3-8b-typed-ledger-a8a3bf", "post-hoc"),
    ("Falcon3-10B", "supp-falcon3-10b-primitive",
     "supp-falcon3-10b-reject-only", "supp-falcon3-10b-typed-ledger",
     "post-hoc"),
    ("Qwen3.5-27B", "scale-qwen35-27b-primitive", "scale-qwen35-27b-reject-only",
     "scale-qwen35-27b-typed-ledger", "scale"),
    # Llama-3.3-70B shipped on 2026-10-08. Until then this row was typeset but
    # not recomputable, which Limitations had to disclose. The records carry
    # benchmark config hash c6344bdb against dc788ed6 for every core lane,
    # because the 7-20B band was lifted through a separate config rather than
    # by editing the protocol; that is why the row is marked "scale" and joins
    # neither the Holm family nor the capability fit.
    ("Llama-3.3-70B", "b23-primitive-erased", "b23-reject-only-erased",
     "b23-typed-ledger-erased", "scale"),
]

# The values as typeset in main-paper Table 1, in the column order printed below.
# Order: silent erased / typed / delta / shuffled, success erased / typed,
# reject-only, TypedLedger, gain.
SHIPPED = {
    "Qwen3.5-9B": (99.7, 4.7, 95.0, 94.5, 0.0, 93.9, 20.8, 45.8, 25.0),
    "Ministral-3-14B": (87.1, 40.9, 46.2, 88.1, 5.8, 24.7, 8.9, 35.8, 26.9),
    "OLMo-3-7B": (72.4, 60.5, 11.8, 85.1, 5.0, 7.5, 5.0, 10.0, 5.0),
    "Gemma-4-12B": (84.1, 40.4, 43.7, 90.2, 6.9, 26.4, 21.7, 49.2, 27.5),
    "Hermes-3-8B": (88.1, 63.2, 25.0, 92.4, 3.6, 15.8, 4.2, 15.3, 11.1),
    "Falcon3-10B": (93.5, 65.4, 28.1, 93.1, 0.0, 0.6, 0.0, 3.9, 3.9),
    "Qwen3.5-27B": (96.5, 2.4, 94.1, 95.1, 1.7, 99.4, 32.2, 51.4, 19.2),
    "Llama-3.3-70B": (70.7, 43.6, 27.0, 70.8, 3.3, 31.4, 15.0, 34.4, 19.4),
}

COLUMNS = ("sil-E", "sil-T", "delta", "sil-S", "E2E-E", "E2E-T", "Rej", "Ledg",
           "gain")


def index_runs(root):
    index = {}
    for path in sorted(root.rglob("*.jsonl")):
        index.setdefault(path.name, path)
    return index


def load(stem, index):
    # Transcripts are preferred because they are the primary record, but only a
    # few families ship those. Every lane also ships its exported per-episode
    # outcome records as <stem>.outcomes.jsonl, which carry the same record
    # structure and are what the rest of the verification suite reads. Without
    # this fallback the script reported four of seven Table 1 rows as SKIPPED
    # and three OLMo cells as nan, which reads as a broken package when in fact
    # the records are present.
    for candidate in (f"{stem}.jsonl", f"{stem}.outcomes.jsonl"):
        path = index.get(candidate)
        if path is not None:
            break
    else:
        # Some lanes ship under a lane-prefixed name, e.g.
        # hermes-matched-repair__evidence-hermes3-8b-reject-only-a8a3bf.jsonl
        # for the stem evidence-hermes3-8b-reject-only-a8a3bf. Match on the
        # suffix so the prefix does not decide whether a lane is found.
        path = next((p for name, p in index.items()
                     if name.endswith(f"{stem}.jsonl")
                     or name.endswith(f"{stem}.outcomes.jsonl")), None)
    if path is None:
        return None
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def silent(records):
    primitive_valid = [call for record in records for call in record["calls"]
                       if call["primitive_valid"]]
    if not primitive_valid:
        return float("nan")
    silent_calls = sum(call["silent_error"] for call in primitive_valid)
    return 100.0 * silent_calls / len(primitive_valid)


def success(records):
    if not records:
        return float("nan")
    return 100.0 * sum(bool(record["success"]) for record in records) / len(records)


def erased_only(records):
    """Recovery lanes run on the erased condition; some files carry only it."""
    erased = [record for record in records if record["condition"] == "erased"]
    return erased or records


def by_condition(records):
    grouped = {}
    for record in records:
        grouped.setdefault(record["condition"], []).append(record)
    return grouped


def row_for(label, primitive_stem, reject_stem, ledger_stem, index):
    # A lane may ship its primitive arm as one file holding all three views, or
    # as one file per view. The B23 70B lane ships the latter, because the
    # server archived each arm separately, so the views are concatenated here
    # rather than reporting the row as un-recomputable.
    primitive = load(primitive_stem, index)
    # The fallback triggers on a primitive file that exists but holds only one
    # view, not only on a missing file: the B23 lane ships
    # b23-primitive-{erased,typed,shuffled}.jsonl separately, so the stem
    # resolves to the erased file alone and the single-view case is what has to
    # be caught here.
    if primitive is not None and len(by_condition(primitive)) < 3:
        prefix = primitive_stem.rsplit("-", 1)[0]
        views = {c: rs for c, rs in by_condition(primitive).items()}
        for view in ("erased", "typed", "shuffled"):
            if view in views:
                continue
            got = load(f"{prefix}-{view}", index)
            if got:
                views[view] = got
        if len(views) == 3:
            primitive = [r for view in ("erased", "typed", "shuffled")
                         for r in views[view]]
    if primitive is None:
        return None, f"missing {primitive_stem}.jsonl"
    grouped = by_condition(primitive)
    missing = [name for name in ("erased", "typed", "shuffled")
               if name not in grouped]
    if missing:
        return None, f"{primitive_stem}.jsonl lacks conditions {missing}"
    values = [silent(grouped["erased"]), silent(grouped["typed"])]
    values.append(values[0] - values[1])
    values.append(silent(grouped["shuffled"]))
    values += [success(grouped["erased"]), success(grouped["typed"])]
    for stem in (reject_stem, ledger_stem):
        records = load(stem, index)
        values.append(float("nan") if records is None
                      else success(erased_only(records)))
    values.append(values[7] - values[6])
    return values, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", type=pathlib.Path,
                        help="package root holding artifacts/ and rebuttal/")
    args = parser.parse_args()

    index = index_runs(args.root)
    header = f"{'Model':16s}" + "".join(f"{name:>8s}" for name in COLUMNS)
    print(header)
    print("-" * len(header))

    failures, skipped = [], []
    for label, primitive, reject, ledger, block in MODELS:
        values, problem = row_for(label, primitive, reject, ledger, index)
        if problem:
            skipped.append(f"{label}: {problem}")
            print(f"{label:16s}  SKIPPED ({problem})")
            continue
        print(f"{label:16s}" + "".join(f"{value:8.1f}" for value in values)
              + f"   [{block}]")
        for name, computed, shipped in zip(COLUMNS, values, SHIPPED[label]):
            # The paper rounds each cell to one decimal, and its delta columns
            # are the rounded difference of the unrounded rates.
            if round(computed, 1) != shipped:
                failures.append(f"{label} {name}: recomputed {computed:.2f}, "
                                f"paper {shipped:.1f}")

    print("\nagainst the values typeset in main-paper Table 1")
    if skipped:
        print("  lanes not present in this package:")
        for note in skipped:
            print(f"    {note}")
    if failures:
        print("  DISAGREEMENTS:")
        for note in failures:
            print(f"    {note}")
        raise SystemExit(1)
    print("  every recomputed cell matches the typeset value.")


if __name__ == "__main__":
    main()
