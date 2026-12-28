#!/usr/bin/env python3
"""Recompute the variable-restatement contrast from the shipped records.

The body reports that variable restatement moves call-level silent error by at
most 2.4 points, and H3's verdict rests on that number, but no supplement section
tabulated the arm. The records do ship, so the figure can be recomputed rather
than quoted on trust. The restatement arm carries its own source bundle, so this
is a cross-revision comparison against the core erased lane and is reported as
descriptive rather than paired inference.

It reads the package it is sitting inside, so it runs from an extracted artifact
with no arguments:

    python3 scripts/recompute_restatement.py

    --root DIR   look under DIR instead of the package this file lives in
"""
import argparse
import json
import sys
from pathlib import Path

MODELS = ["qwen35-9b", "ministral3-14b", "olmo3-7b"]


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def find(root: Path, pattern: str):
    """First member matching a glob, under artifacts/runs or artifacts/outcomes.

    The core families ship transcripts under `runs/`, every other lane ships
    exported per-episode records under `outcomes/`, so both are searched.
    """
    for directory in ("artifacts/runs", "artifacts/outcomes", "rebuttal/runs"):
        for path in sorted((root / directory).glob(pattern)):
            return path
    return None


def rates(rows) -> tuple:
    """(primitive-valid calls, silent calls, successful episodes)."""
    n = e = succ = 0
    for r in rows:
        if r.get("success"):
            succ += 1
        for c in (r.get("calls") or []):
            if not c.get("primitive_valid"):
                continue
            n += 1
            if c.get("silent_error"):
                e += 1
    return n, e, succ


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="package root holding artifacts/ (default: this file's parent)")
    args = ap.parse_args()
    root = args.root.resolve()
    if not (root / "artifacts").is_dir():
        print("no artifacts/ under %s -- pass --root at an extracted artifact" % root)
        return 1

    print("%-16s %-26s %-26s %s" % ("model", "base (core erased)", "restatement", "delta pts"))
    moves = []
    for m in MODELS:
        base_path = find(root, "full-%s-primitive.jsonl" % m)
        rest_path = find(root, "full-%s-primitive-restatement.outcomes.jsonl" % m)
        if base_path is None or rest_path is None:
            print("%-16s  (records not in this package)" % m)
            continue
        base = [r for r in read_jsonl(base_path) if r.get("condition") == "erased"]
        rest = read_jsonl(rest_path)
        if not base or not rest:
            print("%-16s  (empty records)" % m)
            continue
        nb, eb, sb = rates(base)
        nr, er, sr = rates(rest)
        if not nb or not nr:
            print("%-16s  (no primitive-valid calls)" % m)
            continue
        pb, pr = 100.0 * eb / nb, 100.0 * er / nr
        moves.append(abs(pr - pb))
        print("%-16s %6.2f%% (%4d/%-4d)      %6.2f%% (%4d/%-4d)      %+6.2f"
              % (m, pb, eb, nb, pr, er, nr, pr - pb))
        print("%-16s E2E success: %d/%d -> %d/%d" % ("", sb, len(base), sr, len(rest)))
    if moves:
        print("\nlargest absolute call-level movement: %.2f points" % max(moves))
    return 0


if __name__ == "__main__":
    sys.exit(main())
