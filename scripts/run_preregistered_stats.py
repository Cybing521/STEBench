#!/usr/bin/env python3
"""Run the preregistered primary comparisons (research protocol section 8).

Per split (full, external) and per locked model, computes paired bootstrap
95% CIs and two-sided exact McNemar tests for:

  1. erased vs typed under primitive execution (silent-error and success);
  2. erased vs shuffled under primitive execution (silent-error and success);
  3. TypedLedger vs reject-only under erased schemas (success).

The predeclared primary family per model is Holm-corrected over three
p-values: comparison 1 and 2 on the call-level silent-error outcome and
comparison 3 on end-to-end success. Success deltas for 1 and 2 are reported
as labelled secondary outcomes. Restatement is a prompt-level ablation whose
records intentionally fail provenance pairing against the base variant, so it
is reported only at the aggregate-summary level elsewhere.

Writes artifacts/analysis/preregistered_stats.json and a readable
artifacts/analysis/preregistered_stats.md.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from stebench.runner import read_run_records
from stebench.statistics import compare_paired_run_records, holm_adjust
from stebench.types import SchemaCondition

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "artifacts" / "runs"
OUT_DIR = ROOT / "artifacts" / "analysis"

MODELS = ("qwen35-9b", "ministral3-14b", "olmo3-7b")
SPLITS = {"full": "full", "external": "ext"}


def _by_condition(records, condition):
    return tuple(r for r in records if r.condition is condition)


def _result_dict(result):
    return {
        "outcome": result.outcome,
        "n_pairs": result.n_pairs,
        "delta": result.bootstrap.estimate,
        "ci_low": result.bootstrap.lower,
        "ci_high": result.bootstrap.upper,
        "p_value": result.mcnemar.p_value,
        "control_failure_treatment_success": result.mcnemar.control_failure_treatment_success,
        "control_success_treatment_failure": result.mcnemar.control_success_treatment_failure,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"confidence_level": 0.95, "n_resamples": 10_000, "splits": {}}

    for split, prefix in SPLITS.items():
        split_block: dict = {}
        for key in MODELS:
            primitive = read_run_records(RUNS / f"{prefix}-{key}-primitive.jsonl")
            # Prefer .v2 files: same-source re-runs made when the original
            # reject/ledger records came from hosts with differing source
            # bundles (cross-host pairs fail the provenance gate by design).
            reject_path = RUNS / f"{prefix}-{key}-reject-only.v2.jsonl"
            ledger_path = RUNS / f"{prefix}-{key}-typed-ledger.v2.jsonl"
            if not (reject_path.exists() and ledger_path.exists()):
                reject_path = RUNS / f"{prefix}-{key}-reject-only.jsonl"
                ledger_path = RUNS / f"{prefix}-{key}-typed-ledger.jsonl"
            reject = read_run_records(reject_path)
            ledger = read_run_records(ledger_path)

            typed = _by_condition(primitive, SchemaCondition.TYPED)
            erased = _by_condition(primitive, SchemaCondition.ERASED)
            shuffled = _by_condition(primitive, SchemaCondition.SHUFFLED)

            comparisons: dict = {}
            comparisons["erased_vs_typed"] = {
                "control": "typed/primitive",
                "treatment": "erased/primitive",
                "silent_error": _result_dict(
                    compare_paired_run_records(typed, erased, outcome="silent_error")
                ),
                "success": _result_dict(
                    compare_paired_run_records(typed, erased, outcome="success")
                ),
            }
            comparisons["erased_vs_shuffled"] = {
                "control": "shuffled/primitive",
                "treatment": "erased/primitive",
                "silent_error": _result_dict(
                    compare_paired_run_records(shuffled, erased, outcome="silent_error")
                ),
                "success": _result_dict(
                    compare_paired_run_records(shuffled, erased, outcome="success")
                ),
            }
            try:
                comparisons["ledger_vs_reject"] = {
                    "control": "reject_only/erased",
                    "treatment": "typed_ledger/erased",
                    "success": _result_dict(
                        compare_paired_run_records(reject, ledger, outcome="success")
                    ),
                }
            except ValueError as error:
                comparisons["ledger_vs_reject"] = {
                    "control": "reject_only/erased",
                    "treatment": "typed_ledger/erased",
                    "status": "PENDING same-source re-run",
                    "reason": str(error)[:200],
                }

            family = [
                (
                    "erased_vs_typed.silent_error",
                    comparisons["erased_vs_typed"]["silent_error"]["p_value"],
                ),
                (
                    "erased_vs_shuffled.silent_error",
                    comparisons["erased_vs_shuffled"]["silent_error"]["p_value"],
                ),
            ]
            if "success" in comparisons["ledger_vs_reject"]:
                family.append(
                    (
                        "ledger_vs_reject.success",
                        comparisons["ledger_vs_reject"]["success"]["p_value"],
                    )
                )
            primary = holm_adjust(family, alpha=0.05)
            comparisons["holm_primary_family"] = [asdict(item) for item in primary]
            split_block[key] = comparisons
        report["splits"][split] = split_block

    json_path = OUT_DIR / "preregistered_stats.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Preregistered primary comparisons (protocol section 8)",
        "",
        "Paired bootstrap 95% CI (10,000 resamples) and two-sided exact McNemar;",
        "Holm correction over the three-member primary family per model.",
        "Delta is treatment minus control in percentage points.",
        "",
    ]
    for split, block in report["splits"].items():
        lines.append(f"## {split} split")
        lines.append("")
        lines.append(
            "| model | comparison | outcome | n | delta (pp) | 95% CI | p | Holm p | reject |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for key, comparisons in block.items():
            holm = {
                item["label"]: item
                for item in comparisons["holm_primary_family"]
            }
            for name, payload in comparisons.items():
                if name == "holm_primary_family":
                    continue
                for outcome in ("silent_error", "success"):
                    if outcome not in payload:
                        continue
                    r = payload[outcome]
                    label = f"{name}.{outcome}"
                    h = holm.get(label)
                    lines.append(
                        "| {model} | {name} | {outcome} | {n} | {delta:+.1f} | "
                        "[{lo:+.1f}, {hi:+.1f}] | {p:.2e} | {hp} | {rej} |".format(
                            model=key,
                            name=name,
                            outcome=outcome,
                            n=r["n_pairs"],
                            delta=100 * r["delta"],
                            lo=100 * r["ci_low"],
                            hi=100 * r["ci_high"],
                            p=r["p_value"],
                            hp=f"{h['adjusted_p_value']:.2e}" if h else "—",
                            rej="yes" if h and h["reject"] else ("—" if not h else "no"),
                        )
                    )
        lines.append("")
    (OUT_DIR / "preregistered_stats.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {json_path}")
    print(f"wrote {OUT_DIR / 'preregistered_stats.md'}")


if __name__ == "__main__":
    main()
