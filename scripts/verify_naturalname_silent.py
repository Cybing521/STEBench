#!/usr/bin/env python3
"""W4: paired episode-level silent-error tests for the natural-name build.

The abstract and Section 6.1 report the natural-name confirmatory contrast as
episode-level paired silent error, erased minus typed, at -0.6 / +2.8 / +1.1
points, of which only Ministral's records ship, so only that one is tested. The
supplement's paired-test table
(tab:supp-tests-naming) covers the success domain and one call-level silent
contrast, but not these three episode-level contrasts, while the supplement
states that no reported difference rests on a bare point estimate.

This recomputes them from the shipped per-episode records using the same
conventions declared in the paper: the pairing unit is the task instance,
episode-level binary outcomes, 95% paired-bootstrap intervals with 10,000
resamples, and two-sided exact McNemar tests.

Usage:
    python3 verify_naturalname_silent.py <lane-dir>

Read-only: prints a table and writes nothing.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260715


def episode_silent(row: dict) -> int:
    """1 if the trajectory contains at least one executed, primitive-valid,
    unrejected semantic error; else 0. Mirrors the paper's definition."""
    for call in row.get("calls") or []:
        if (call.get("executed")
                and call.get("primitive_valid")
                and not call.get("rejected")
                and call.get("silent_error")):
            return 1
    return 0


def load(path: Path) -> dict[tuple[str, str], int]:
    """pair_id -> episode-level silent indicator, per condition."""
    out: dict[tuple[str, str], int] = {}
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out[(row["condition"], row["pair_id"])] = episode_silent(row)
    return out


def paired_differences(left: dict, right: dict) -> list[int]:
    """left - right over the shared pairing keys, in a stable order."""
    keys = sorted(set(left) & set(right))
    return [left[k] - right[k] for k in keys]


def mean(xs: list[int]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(diffs: list[int], seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Paired bootstrap over task instances."""
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * BOOTSTRAP_RESAMPLES)]
    hi = means[min(int(0.975 * BOOTSTRAP_RESAMPLES), BOOTSTRAP_RESAMPLES - 1)]
    return lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def report(model: str, left_name: str, left: dict, right_name: str, right: dict) -> dict:
    diffs = paired_differences(left, right)
    n = len(diffs)
    point = mean(diffs) * 100
    # The bootstrap averages raw paired differences, which are -1/0/+1, so its
    # interval comes back in proportions. It has to be scaled by the same 100 as
    # the point estimate or the printed interval is ~50x too narrow and the point
    # estimate falls outside its own confidence interval. This was wrong on
    # 2026-10-07 and the manuscript quoted the unscaled pair.
    lo, hi = (v * 100 for v in bootstrap_ci(diffs))
    gained = sum(1 for d in diffs if d == 1)
    lost = sum(1 for d in diffs if d == -1)
    p = mcnemar_exact(gained, lost)
    print(f"{model:20s} {left_name} - {right_name}: "
          f"{point:+6.2f} [{lo:+6.2f},{hi:+6.2f}]  "
          f"{gained:3d}/{lost:<3d} discordant  p={p:.3g}  n={n}")
    return {"model": model, "point": point, "lo": lo, "hi": hi,
            "gained": gained, "lost": lost, "p": p, "n": n}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    lane_dir = Path(sys.argv[1])

    pairs = []
    for path in sorted(lane_dir.glob("*natural-names*primitive*.outcomes.jsonl")):
        if "opaque" in path.name:
            continue
        table = load(path)
        by_cond: dict[str, dict[str, int]] = defaultdict(dict)
        for (cond, pid), val in table.items():
            by_cond[cond][pid] = val
        model = path.name.split("-primitive")[0]
        model = model.split("naming-single-factor__rebuttal-natural-names-")[0]
        if "erased" in by_cond and "typed" in by_cond:
            pairs.append((model, by_cond["erased"], by_cond["typed"]))
        else:
            print(f"  (skipping {path.name}: conditions {sorted(by_cond)})")

    if not pairs:
        print("No natural-name primitive lanes found in the given directory.")
        return 1

    print("Episode-level paired silent error, natural-name build "
          f"({BOOTSTRAP_RESAMPLES:,} paired-bootstrap resamples, seed {BOOTSTRAP_SEED}, "
          "two-sided exact McNemar)\n")
    results = [report(m, "erased", e, "typed", t) for m, e, t in pairs]

    print("\nPrinting convention: point estimate in percentage points, "
          "interval in percentage points.\n")
    n_null = sum(1 for r in results if r["p"] > 0.1)
    print(f"{n_null}/{len(results)} contrasts have p > 0.1 "
          "(the natural-name null).")
    for r in results:
        if r["p"] <= 0.1:
            print(f"  CONTRADICTS the abstract: {r['model']} p={r['p']:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
