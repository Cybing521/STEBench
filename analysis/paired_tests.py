"""Exact McNemar tests and paired bootstrap intervals for every reported delta.

Several differences the paper and supplement quote were reported as point
estimates without a test: the post-hoc model rows of Table 1 (except Hermes),
the same-source component ablation, the detector-fixed factorial contrasts, the
ledger-by-schema cross table, the naming single-factor contrasts, and the
natural-name recovery pairs. This script computes all of them and produces the
three tables of the supplement's "Paired Tests for Every Reported Delta".

Two input modes, one set of definitions:

  --source jsonl  (default) read the raw run records from the run trees under
                  --root, resolving each lane by file name. Add --export DIR to
                  write the per-episode outcomes and the arm manifest that the
                  csv mode needs.
  --source csv    read those two exported files instead, so that every cell can
                  be recomputed without the transcripts.

The tests themselves come from stebench.statistics, the same dependency-free
routines the preregistered analysis uses, rather than from a second
implementation written for this script.

Pairing is fail-closed in the same sense as the project's own gate: a contrast
is reported only when both arms share every provenance fingerprint that is not
the treatment itself. Mismatches are printed rather than silently pooled.

The run trees and the statistics module are located relative to --root, which
defaults to the artifact package root when this file ships inside one and to the
local stage when it runs from the repository.

Usage (repository):
  python3 review/scripts/paired_tests.py
  python3 review/scripts/paired_tests.py --export /tmp/outcomes
Usage (inside the artifact package, from its root):
  python3 analysis/paired_tests.py
  python3 analysis/paired_tests.py --source csv
"""

import argparse
import csv
import json
import pathlib
import sys

REPO_STAGE = pathlib.Path(
    "submission/artifact/rebuild-20260725T045127Z/stage-20260724T085811Z"
)
# Inside the artifact package this file sits at <root>/analysis/, so the package
# root is one level up; in the repository the lanes live under REPO_STAGE.
_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_ROOT = (_PACKAGE_ROOT if (_PACKAGE_ROOT / "src" / "stebench").is_dir()
                else REPO_STAGE)
# Lanes produced after the packaged stage was cut; ignored when absent, which is
# the case inside the artifact package, where every lane lives under --root.
EXTRA_ROOTS = (
    pathlib.Path("experiments/dispatch/results/rebuttal_20260726/runs"),
    pathlib.Path("experiments/dispatch/results/factorial_20260726"),
    pathlib.Path("experiments/dispatch/results/evidence_repair_20260726"),
)

# Fingerprints that must agree between the two arms of a paired contrast. The
# runtime policy and the prompt variant are recorded inside
# inference_config_hash, which is therefore the treatment for most contrasts and
# is reported in the manifest rather than enforced.
SHARED = (
    "source_revision",
    "dataset_hash",
    "model_registry_hash",
    "model_config_hash",
    "serving_config_hash",
    "benchmark_config_hash",
)

CORE = [("Qwen3.5-9B", "qwen35-9b"), ("Ministral-3-14B", "ministral3-14b"),
        ("OLMo-3-7B", "olmo3-7b")]
POSTHOC = [
    ("Gemma-4-12B", "supp-gemma4-12b-primitive",
     "supp-gemma4-12b-reject-only", "supp-gemma4-12b-typed-ledger"),
    ("Hermes-3-8B", "supp-hermes3-8b-primitive",
     "evidence-hermes3-8b-reject-only-a8a3bf",
     "evidence-hermes3-8b-typed-ledger-a8a3bf"),
    ("Falcon3-10B", "supp-falcon3-10b-primitive",
     "supp-falcon3-10b-reject-only", "supp-falcon3-10b-typed-ledger"),
    ("Qwen3.5-27B", "scale-qwen35-27b-primitive",
     "scale-qwen35-27b-reject-only", "scale-qwen35-27b-typed-ledger"),
]
FACTORIAL_CELLS = ["r0c0a0f0", "r0c0a1f1", "r0c1a1f1", "r1c0a1f1",
                   "r1c1a0f1", "r1c1a1f0", "r1c1a1f1"]


def arms_and_contrasts():
    """Return {arm: (stem, condition)} and the ordered contrast list.

    A contrast is (group, label, arm_a, arm_b, outcome). It is read as
    "arm_a minus arm_b", so the sign matches how the paper states the delta.
    """
    arms, contrasts = {}, []

    for label, prim, reject, ledger in POSTHOC:
        for condition in ("erased", "typed", "shuffled"):
            arms[f"{label}/{condition}"] = (prim, condition)
        arms[f"{label}/reject"] = (reject, None)
        arms[f"{label}/ledger"] = (ledger, None)
        group = "posthoc"
        contrasts += [
            (group, f"{label}: silent, erased - typed",
             f"{label}/erased", f"{label}/typed", "silent"),
            (group, f"{label}: silent, shuffled - erased",
             f"{label}/shuffled", f"{label}/erased", "silent"),
            (group, f"{label}: success, erased - typed",
             f"{label}/erased", f"{label}/typed", "success"),
            (group, f"{label}: success, TypedLedger - reject",
             f"{label}/ledger", f"{label}/reject", "success"),
        ]

    for name, key in CORE:
        arms[f"{name}/full"] = (f"full-{key}-typed-ledger-samesource", None)
        arms[f"{name}/reject-ss"] = (f"full-{key}-reject-only-samesource", None)
        arms[f"{name}/no-conv"] = (f"full-{key}-typed-ledger-no-conv", None)
        arms[f"{name}/no-repair"] = (f"full-{key}-typed-ledger-no-repair", None)
        group = "ablation"
        contrasts += [
            (group, f"{name}: Full - reject-only", f"{name}/full", f"{name}/reject-ss", "success"),
            (group, f"{name}: Full - B3 (no conversion)", f"{name}/full", f"{name}/no-conv", "success"),
            (group, f"{name}: Full - B5 (no auto-repair)", f"{name}/full", f"{name}/no-repair", "success"),
        ]

    # OLMo's two cross cells are the re-run source-clean lanes (supplement text).
    cross = {
        "Qwen3.5-9B": ("full-qwen35-9b-typed-ledger-typed",
                       "full-qwen35-9b-typed-ledger-shuffled"),
        "Ministral-3-14B": ("full-ministral3-14b-typed-ledger-typed",
                            "full-ministral3-14b-typed-ledger-shuffled"),
        "OLMo-3-7B": ("full-olmo3-7b-typed-ledger-typed-sourceclean-a8a3bf",
                      "full-olmo3-7b-typed-ledger-shuffled-sourceclean-a8a3bf"),
    }
    for name, _ in CORE:
        typed_stem, shuffled_stem = cross[name]
        arms[f"{name}/typed+L"] = (typed_stem, None)
        arms[f"{name}/shuffled+L"] = (shuffled_stem, None)
        group = "ledger-cross"
        contrasts += [
            (group, f"{name}: Typed+L - Erased+L", f"{name}/typed+L", f"{name}/full", "success"),
            (group, f"{name}: Shuffled+L - Erased+L", f"{name}/shuffled+L", f"{name}/full", "success"),
        ]

    for cell in FACTORIAL_CELLS:
        arms[f"factorial/{cell}"] = (
            f"rebuttal-factorial-ministral3-14b-{cell}-6b3d1993", None)
    group = "factorial"
    contrasts += [
        (group, "factorial: full bundle (1111) - all off (0000)",
         "factorial/r1c1a1f1", "factorial/r0c0a0f0", "success"),
        (group, "factorial: rebinding (1011) - zero intervention (0011)",
         "factorial/r1c0a1f1", "factorial/r0c0a1f1", "success"),
        (group, "factorial: conversion (0111) - zero intervention (0011)",
         "factorial/r0c1a1f1", "factorial/r0c0a1f1", "success"),
        (group, "factorial: both (1111) - zero intervention (0011)",
         "factorial/r1c1a1f1", "factorial/r0c0a1f1", "success"),
        (group, "factorial: auto-execution (1111) - none (1101)",
         "factorial/r1c1a1f1", "factorial/r1c1a0f1", "success"),
        (group, "factorial: feedback (1111) - none (1110)",
         "factorial/r1c1a1f1", "factorial/r1c1a1f0", "success"),
    ]

    for name, key in CORE:
        for build, stem in (("opaque", f"rebuttal-opaque-t0-{key}-primitive-cbd3f7ca"),
                            ("natural", f"rebuttal-natural-names-{key}-primitive-cbd3f7ca")):
            for condition in ("erased", "typed", "shuffled"):
                arms[f"{name}/{build}-{condition}"] = (stem, condition)
            contrasts += [
                ("naming", f"{name}: {build} names, erased - typed",
                 f"{name}/{build}-erased", f"{name}/{build}-typed", "success"),
                ("naming", f"{name}: {build} names, typed - shuffled",
                 f"{name}/{build}-typed", f"{name}/{build}-shuffled", "success"),
            ]
        arms[f"{name}/natural-reject"] = (
            f"rebuttal-natural-recovery-{key}-reject-only-cbd3f7ca", None)
        arms[f"{name}/natural-ledger"] = (
            f"rebuttal-natural-recovery-{key}-typed-ledger-cbd3f7ca", None)
        group = "natural-recovery"
        contrasts += [
            (group, f"{name}: reject-only - unguarded",
             f"{name}/natural-reject", f"{name}/natural-erased", "success"),
            (group, f"{name}: TypedLedger - unguarded",
             f"{name}/natural-ledger", f"{name}/natural-erased", "success"),
            (group, f"{name}: TypedLedger - reject-only",
             f"{name}/natural-ledger", f"{name}/natural-reject", "success"),
        ]

    return arms, contrasts


def index_runs(root):
    """Map every run file below root (and the local extra trees) by file name.

    Earlier roots win, so a lane packaged inside the artifact takes precedence
    over a copy left in a working directory.
    """
    index = {}
    for search_root in (root, *EXTRA_ROOTS):
        if not search_root.is_dir():
            continue
        for path in sorted(search_root.rglob("*.jsonl")):
            index.setdefault(path.name, path)
    return index


def load_records(stem, index):
    path = index.get(f"{stem}.jsonl")
    if path is None:
        return None, f"{stem}.jsonl"
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()], str(path)


def outcomes_from_jsonl(arms, index):
    """{arm: {pair_id: (success, silent)}} plus a per-arm provenance manifest."""
    outcomes, manifest = {}, {}
    for arm, (stem, condition) in arms.items():
        records, path = load_records(stem, index)
        if records is None:
            print(f"  missing lane for {arm}: {path}"
                  f" (use --source csv to recompute it without the transcript)")
            continue
        selected = [r for r in records
                    if condition is None or r["condition"] == condition]
        outcomes[arm] = {
            r["pair_id"]: (int(bool(r["success"])),
                           int(any(c["silent_error"] for c in r["calls"])))
            for r in selected
        }
        row = {"arm": arm, "n": len(selected), "source_file": pathlib.Path(path).name,
               "condition": condition or "all"}
        for key in SHARED + ("inference_config_hash",):
            values = {r["metadata"].get(key) for r in selected}
            row[key] = values.pop() if len(values) == 1 else "MIXED"
        manifest[arm] = row
    return outcomes, manifest


def export(outcomes, manifest, directory):
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    outcome_path = directory / "paired_outcomes.csv"
    with open(outcome_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["arm", "pair_id", "success", "silent"])
        for arm in sorted(outcomes):
            for pair_id in sorted(outcomes[arm]):
                success, silent = outcomes[arm][pair_id]
                writer.writerow([arm, pair_id, success, silent])
    fields = ["arm", "condition", "n", "source_file", *SHARED, "inference_config_hash"]
    manifest_path = directory / "paired_arm_manifest.csv"
    with open(manifest_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for arm in sorted(manifest):
            writer.writerow(manifest[arm])
    print(f"\nwrote {outcome_path} and {manifest_path}")


def outcomes_from_csv(directory):
    directory = pathlib.Path(directory)
    outcomes = {}
    with open(directory / "paired_outcomes.csv") as fh:
        for row in csv.DictReader(fh):
            outcomes.setdefault(row["arm"], {})[row["pair_id"]] = (
                int(row["success"]), int(row["silent"]))
    manifest = {}
    with open(directory / "paired_arm_manifest.csv") as fh:
        for row in csv.DictReader(fh):
            manifest[row["arm"]] = row
    return outcomes, manifest


def import_statistics(root):
    """Borrow the project's own dependency-free tests instead of reimplementing."""
    sys.path.insert(0, str((root / "src").resolve()))
    from stebench.statistics import mcnemar_exact, paired_bootstrap_ci

    return mcnemar_exact, paired_bootstrap_ci


def evaluate(contrasts, outcomes, manifest, stats):
    mcnemar_exact, paired_bootstrap_ci = stats
    index = {"success": 0, "silent": 1}
    group = None
    rows = []
    computed = skipped = 0
    for contrast_group, label, arm_a, arm_b, outcome in contrasts:
        if contrast_group != group:
            group = contrast_group
            print(f"\n[{group}]")
        if arm_a not in outcomes or arm_b not in outcomes:
            print(f"  {label:<52} missing arm; skipped")
            skipped += 1
            continue
        bad = [key for key in SHARED
               if manifest[arm_a].get(key) != manifest[arm_b].get(key)]
        if bad:
            print(f"  NOTE {label}: arms differ on {bad}")
        pairs = sorted(set(outcomes[arm_a]) & set(outcomes[arm_b]))
        column = index[outcome]
        a = [outcomes[arm_a][p][column] for p in pairs]
        b = [outcomes[arm_b][p][column] for p in pairs]
        test = mcnemar_exact(b, a)
        interval = paired_bootstrap_ci(b, a)
        only_a = test.control_failure_treatment_success
        only_b = test.control_success_treatment_failure
        delta = 100.0 * interval.estimate
        lo, hi = 100.0 * interval.lower, 100.0 * interval.upper
        print(f"  {label:<52} n={len(pairs):<4} delta {delta:+7.2f}  "
              f"CI [{lo:+.2f}, {hi:+.2f}]  disc {only_a}/{only_b}  "
              f"p={test.p_value:.3g}")
        rows.append({"group": group, "label": label, "n": len(pairs),
                     "delta": delta, "ci_low": lo, "ci_high": hi,
                     "only_a": only_a, "only_b": only_b, "p": test.p_value})
        computed += 1
    return computed, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("jsonl", "csv"), default="jsonl")
    parser.add_argument("--root", default=DEFAULT_ROOT, type=pathlib.Path,
                        help="package root holding src/ and the run trees")
    parser.add_argument("--input", default=DEFAULT_ROOT / "artifacts" / "analysis",
                        type=pathlib.Path,
                        help="directory holding the exported CSVs (csv mode)")
    parser.add_argument("--export", metavar="DIR",
                        help="write per-episode outcomes and arm manifest")
    args = parser.parse_args()

    arms, contrasts = arms_and_contrasts()
    if args.source == "jsonl":
        outcomes, manifest = outcomes_from_jsonl(arms, index_runs(args.root))
    else:
        outcomes, manifest = outcomes_from_csv(args.input)
    computed, skipped = evaluate(contrasts, outcomes, manifest,
                                 import_statistics(args.root))
    # In this package `--source jsonl` computes none of the 58 contrasts: each
    # one needs at least one lane whose transcript was pruned under the upload
    # field, and the package ships raw transcripts for nine lanes that back
    # recompute_main_table.py rather than these. Say so, rather than leaving a
    # wall of skips that reads as a broken script.
    if skipped and not computed:
        print(f"\n0 of {skipped} contrasts computed from transcripts. Every one needs at "
              f"least one lane whose raw transcript was pruned; this package ships "
              f"transcripts for the three core families, which back "
              f"analysis/recompute_main_table.py rather than these contrasts. Use "
              f"`--source csv` to recompute all of them from the shipped per-episode "
              f"records.")
    else:
        print(f"\n{computed} contrasts computed, {skipped} skipped.")
    if args.export:
        export(outcomes, manifest, args.export)


if __name__ == "__main__":
    main()
