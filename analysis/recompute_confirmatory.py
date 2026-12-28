"""Recompute the episode-level confirmatory contrast for all three preregistered
families straight out of the shipped paired_outcomes.csv.

The manuscript prints a point estimate, a paired bootstrap CI and an exact
McNemar p for each family. The audit only checked the point estimate against the
records, which is how "and $-6.1$" survived a revision with its interval and p
value cut off. This recomputes all three quantities and fails closed when the
manuscript and the records disagree.

Reads artifacts/analysis/paired_outcomes.csv, found either next to this file (the
layout inside the artifact package) or, failing that, out of the package zip in the
repository. The two lanes are separate arms in one file and must not be pooled:
opaque-* and natural-* are different source revisions and different experiments.

This ships inside the artifact package, because the supplement tells a reader that
`recompute_confirmatory.py` reproduces all three confirmatory values and a pointer
to a file that is not there is a dead end.

Usage:
  python3 recompute_confirmatory.py            # from a repo checkout or a package root
"""

import csv
import io
import math
import os
import pathlib
import random
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
ZIP = ROOT / "submission" / "artifact" / "stebench-typedledger-anonymous.zip"
MEMBER = "stage-20260724T085811Z/artifacts/analysis/paired_outcomes.csv"

RESAMPLES = 10000
# The seed the paper declares. This is stebench.statistics.DEFAULT_RANDOM_SEED
# (statistics.py line 13) and the seed every other interval in the supplement is
# computed under, so it is the only seed that can reproduce them.
#
# This script said 20261001 until 2026-10-08. That seed is not declared anywhere,
# and it moved all three printed endpoints by one 1/360 step: Qwen +89.72 -> the
# printed +89.7, Ministral +15.28 -> +15.3, OLMo -0.56 -> -0.6. Under the
# declared seed the same data give +82.78/+90.00, +15.56/+24.17, -11.67/-0.83.
# So the manuscript's three confirmatory intervals were the only numbers in the
# paper that a reviewer following the declared convention could not reproduce.
# The quantile rule is NOT the cause: this file's integer index
# (means[int(0.025*B)]) and the shipped _quantile() linear interpolation return
# identical values at 2dp under either seed, so only the seed moved the numbers.
SEED = 20260715

# What the manuscript prints, so this script fails closed instead of reporting a
# recompute that merely looks plausible. Values are (point, lo, hi, discordant k, l).
PRINTED = {
    "Qwen3.5-9B": (86.4, 82.8, 90.0, 311, 0),
    "Ministral-3-14B": (19.7, 15.6, 24.2, 75, 4),
    "OLMo-3-7B": (-6.1, -11.7, -0.8, 41, 63),
}


def mcnemar_exact(k, l):
    """Two-sided exact McNemar on the discordant pairs."""
    n = k + l
    if n == 0:
        return 1.0
    lo = min(k, l)
    tail = sum(math.comb(n, i) for i in range(lo + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def boot_ci(diffs, resamples=RESAMPLES, seed=SEED):
    """Paired bootstrap over task instances, the paper's stated procedure."""
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n * 100.0)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return lo, hi


def load_rows():
    """paired_outcomes.csv from beside this file, else from the package zip."""
    for candidate in (HERE / "artifacts" / "analysis" / "paired_outcomes.csv",
                      HERE.parent / "artifacts" / "analysis" / "paired_outcomes.csv"):
        if candidate.is_file():
            print(f"reading {candidate}")
            with candidate.open(encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    if ZIP.is_file():
        print(f"reading {MEMBER} from {ZIP}")
        with zipfile.ZipFile(ZIP) as z:
            return list(csv.DictReader(io.TextIOWrapper(
                z.open(MEMBER), encoding="utf-8")))
    raise SystemExit(
        "paired_outcomes.csv not found next to this script, and no package zip at "
        f"{ZIP}. Run it from the artifact package root, or from a repo checkout."
    )


def main():
    rows = load_rows()

    by = {}
    for r in rows:
        model, cond = r["arm"].split("/")
        by.setdefault((model, cond), {})[r["pair_id"]] = r

    fams = [("Qwen3.5-9B", "opaque-erased", "opaque-typed"),
            ("Ministral-3-14B", "opaque-erased", "opaque-typed"),
            ("OLMo-3-7B", "opaque-erased", "opaque-typed")]
    failures = []
    for model, ca, cb in fams:
        A, B = by[(model, ca)], by[(model, cb)]
        ids = sorted(set(A) & set(B))
        iv = lambda d, p: 1 if d[p]["silent"] == "1" else 0
        diffs = [iv(A, p) - iv(B, p) for p in ids]
        delta = sum(diffs) / len(diffs) * 100.0
        k = sum(1 for d in diffs if d == 1)
        l = sum(1 for d in diffs if d == -1)
        lo, hi = boot_ci(diffs)
        p = mcnemar_exact(k, l)
        print(f"{model}")
        print(f"  n={len(ids)}  erased-minus-typed = {delta:+.1f} "
              f"[{lo:+.1f}, {hi:+.1f}]  discordant {k}/{l}  "
              f"McNemar exact p={p:.3g}")

        # Checked against the printed manuscript, not just reported. The interval
        # ends on a 1/360 grid (0.28pp), so a one-step drift is the smallest
        # thing a wrong seed or a wrong quantile rule can produce, and it is
        # invisible without this comparison.
        p_delta, p_lo, p_hi, p_k, p_l = PRINTED[model]
        bad = []
        if abs(delta - p_delta) > 0.05:
            bad.append(f"point {delta:+.2f} vs printed {p_delta:+.1f}")
        if abs(round(lo, 1) - p_lo) > 0.05:
            bad.append(f"lo {lo:+.2f} vs printed {p_lo:+.1f}")
        if abs(round(hi, 1) - p_hi) > 0.05:
            bad.append(f"hi {hi:+.2f} vs printed {p_hi:+.1f}")
        if (k, l) != (p_k, p_l):
            bad.append(f"discordant {k}/{l} vs printed {p_k}/{p_l}")
        if bad:
            failures.append(f"{model}: " + "; ".join(bad))

    print()
    if failures:
        print("MANUSCRIPT DISAGREES WITH THE RECOMPUTE (seed %d):" % SEED)
        for f in failures:
            print("  " + f)
        return 1
    print("All three confirmatory values reproduce from the shipped package under the "
          "declared seed %d." % SEED)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())