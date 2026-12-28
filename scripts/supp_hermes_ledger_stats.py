#!/usr/bin/env python3
"""Post-hoc R2: Hermes reject-only vs TypedLedger paired stats (not preregistered)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REJECT = ROOT / "artifacts/runs/supp-hermes3-8b-reject-only.jsonl"
LEDGER = ROOT / "artifacts/runs/supp-hermes3-8b-typed-ledger.jsonl"
OUT = ROOT / "artifacts/analysis/supp_hermes_ledger_vs_reject.json"


def load(path: Path) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            by_id[o["task_id"]] = o
    return by_id


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar using binomial mid-p-ish exact (n=b+c)."""
    n = b + c
    if n == 0:
        return 1.0
    # sum of binomial tail both sides
    # P = 2 * sum_{k=0}^{min(b,c)} Binom(n,k) / 2^n
    from math import comb

    k = min(b, c)
    s = sum(comb(n, i) for i in range(k + 1))
    p = min(1.0, 2.0 * s / (2**n))
    return p


def bootstrap_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(a)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = 100.0 * (b[idx].mean() - a[idx].mean())
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return float(deltas.mean()), float(lo), float(hi)


def main() -> None:
    rej = load(REJECT)
    led = load(LEDGER)
    if len(led) != 360:
        raise SystemExit(f"expected 360 ledger records, found {len(led)}")
    if len(rej) != 360:
        raise SystemExit(f"expected 360 reject records, found {len(rej)}")
    common = sorted(set(rej) & set(led))
    if len(common) != 360:
        raise SystemExit(f"expected 360 paired task_ids, found {len(common)}")

    r_succ = np.array([1 if rej[t]["success"] else 0 for t in common], dtype=float)
    l_succ = np.array([1 if led[t]["success"] else 0 for t in common], dtype=float)

    # McNemar discordant pairs: b = reject success & ledger fail; c = reject fail & ledger success
    b = int(((r_succ == 1) & (l_succ == 0)).sum())
    c = int(((r_succ == 0) & (l_succ == 1)).sum())
    p = mcnemar_exact(b, c)
    delta_pp = 100.0 * (l_succ.mean() - r_succ.mean())
    mean_boot, lo, hi = bootstrap_delta(r_succ, l_succ)

    # recovery / silent / false reject descriptive from ledger
    silent_calls = 0
    prim_valid = 0
    false_rej = 0
    oracle_valid = 0
    recover_ok = 0
    recover_n = 0
    for t in common:
        for call in led[t].get("calls") or []:
            if call.get("primitive_valid"):
                prim_valid += 1
                if call.get("silent_error"):
                    silent_calls += 1
            if call.get("oracle_valid"):
                oracle_valid += 1
                if call.get("rejected"):
                    false_rej += 1
            if call.get("recovery_attempted"):
                recover_n += 1
                if call.get("recovery_success"):
                    recover_ok += 1

    depths = {}
    for t in common:
        d = led[t].get("depth")
        depths.setdefault(d, 0)
        depths[d] += 1

    out = {
        "n_pairs": 360,
        "reject_e2e_success_pct": round(100.0 * float(r_succ.mean()), 1),
        "ledger_e2e_success_pct": round(100.0 * float(l_succ.mean()), 1),
        "delta_pp": round(delta_pp, 1),
        "bootstrap_mean_pp": round(mean_boot, 1),
        "bootstrap_ci95_pp": [round(lo, 1), round(hi, 1)],
        "mcnemar_b_reject_only_ledger_fail": b,
        "mcnemar_c_reject_fail_ledger_only": c,
        "mcnemar_exact_p": p,
        "ledger_silent_error_rate_among_prim_valid_calls_pct": (
            round(100.0 * silent_calls / prim_valid, 1) if prim_valid else None
        ),
        "ledger_false_rejection_rate_pct": (
            round(100.0 * false_rej / oracle_valid, 1) if oracle_valid else 0.0
        ),
        "recovery_success": f"{recover_ok}/{recover_n}",
        "depth_counts": depths,
        "reject_path": str(REJECT),
        "ledger_path": str(LEDGER),
        "note": "post-hoc supplementary; not preregistered; not Holm-corrected primary family",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
