"""Tabulate every lane's aggregate outcomes and provenance in one CSV.

Upload limits keep this package from carrying the raw transcripts of every
post-hoc lane, so the shipped `artifacts/analysis/lane_aggregates.csv` covers
*all* lanes of the project, including those whose transcripts were subset out.
Each row is one lane restricted to one schema condition (plus an `all` row) and
carries the full set of numerators and denominators behind the paper's numbers,
so any reported cell can be checked without the transcript it came from.

The aggregates are not recomputed here: every row is `aggregate_metrics` from
stebench.metrics, the same fail-closed routine the paper's tables use, which
refuses records lacking complete provenance. The provenance columns report the
value shared by the lane's records, or MIXED when a lane spans more than one.

Usage:
  python3 analysis/lane_aggregates.py --root . --output artifacts/analysis/lane_aggregates.csv
  python3 analysis/lane_aggregates.py --root . --extra ../other/runs --output /tmp/all.csv
"""

import argparse
import csv
import pathlib
import sys

PROVENANCE = (
    "source_revision",
    "dataset_hash",
    "model_registry_hash",
    "model_config_hash",
    "serving_config_hash",
    "benchmark_config_hash",
    "inference_config_hash",
    "prompt_variant",
)
METRIC_COLUMNS = (
    "run_count", "call_count", "primitive_valid_call_count",
    "malformed_call_count", "end_to_end_success_count",
    "end_to_end_success_rate", "run_silent_error_count",
    "run_silent_error_rate", "call_silent_error_count",
    "call_silent_error_rate", "run_semantic_error_count",
    "call_semantic_error_count", "recovery_attempt_count",
    "recovery_success_count", "recovery_success_rate", "rejection_count",
    "oracle_valid_call_count", "false_rejection_count", "false_rejection_rate",
    "mean_calls_per_run", "mean_first_error_depth", "mean_propagation_length",
    "total_tokens", "mean_total_tokens_per_run", "mean_run_latency_ms",
)


def import_stebench(root):
    sys.path.insert(0, str((root / "src").resolve()))
    from stebench.metrics import aggregate_metrics
    from stebench.runner import read_run_records

    return aggregate_metrics, read_run_records


def shared_value(records, key):
    values = {record.metadata.get(key) for record in records}
    if len(values) == 1:
        value = values.pop()
        return "" if value is None else value
    return "MIXED"


def rows_for_lane(path, root, records, aggregate_metrics):
    conditions = sorted({record.condition for record in records})
    groups = [("all", records)]
    if len(conditions) > 1:
        groups += [(name, [r for r in records if r.condition == name])
                   for name in conditions]
    elif conditions:
        groups = [(conditions[0], records)]

    rows = []
    for condition, subset in groups:
        if not subset:
            continue
        metrics = aggregate_metrics(subset).to_dict()
        row = {
            "lane": path.stem,
            "directory": path.parent.relative_to(root).as_posix(),
            "condition": condition,
        }
        row.update({name: metrics[name] for name in METRIC_COLUMNS})
        row.update({name: shared_value(subset, name) for name in PROVENANCE})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", type=pathlib.Path,
                        help="package root holding src/ and the run trees")
    parser.add_argument("--extra", nargs="*", default=[], type=pathlib.Path,
                        help="additional run trees to include")
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    aggregate_metrics, read_run_records = import_stebench(args.root)

    paths = {}
    for tree in (args.root, *args.extra):
        if not tree.is_dir():
            print(f"  skipped missing tree: {tree}")
            continue
        for path in sorted(tree.rglob("*.jsonl")):
            if "datasets" in path.parts:
                continue
            paths.setdefault(path.name, (path, tree))

    rows, skipped = [], []
    for name, (path, tree) in sorted(paths.items()):
        try:
            records = read_run_records(path)
        except Exception as error:                     # noqa: BLE001
            skipped.append(f"{name}: {type(error).__name__}: {error}")
            continue
        if not records:
            skipped.append(f"{name}: no records")
            continue
        try:
            rows += rows_for_lane(path, tree, list(records), aggregate_metrics)
        except Exception as error:                     # noqa: BLE001
            skipped.append(f"{name}: {type(error).__name__}: {error}")

    fields = ["lane", "directory", "condition", *METRIC_COLUMNS, *PROVENANCE]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lanes = len({row["lane"] for row in rows})
    print(f"wrote {args.output}: {lanes} lanes, {len(rows)} rows")
    if skipped:
        print(f"  {len(skipped)} lane(s) skipped:")
        for note in skipped:
            print(f"    {note}")


if __name__ == "__main__":
    main()
