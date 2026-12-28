# Qwen3.5-9B natural-name lane

Added 2026-10-08. Amendment `stebench-revision/AMENDMENT-11-QWEN9B-NATURAL-NAME.md`
(commit f67f54f) fixed the model, arms, tests and gates before any episode of this
lane existed. Run on the GPU serving host 2026-10-07 16:13Z onward.

## Why these records were not here before

`stebench-revision/b16-natural-name-provenance.json` recorded that the literals
91.4 and 98.6 cite a lane named `naming-single-factor__rebuttal-natural-names-*`
that does not ship, so Table `tab:natural` could not be rebuilt and neither could
the Limitations sentence that repeats those numbers. This lane is that run.

## Arms

| File | Policy / condition | n | What it backs |
|---|---|---:|---|
| `nn-qwen9b-erased-primitive.jsonl` | primitive / erased | 360 | Table tab:natural no-guard cell: 98.61% success, 37 silent calls over 1442 calls | revision `a8a3bfbc` |
| `nn-qwen9b-typed-primitive.jsonl` | primitive / typed | 360 | N1 baseline for the naming contrast; 98.33% success | revision `a8a3bfbc` |
| `nn-qwen9b-erased-typed_ledger.jsonl` | typed_ledger / erased | 360 | Table tab:natural ledger cell: 91.39% success, 0 silent calls | revision `a8a3bfbc` |
| `nn-qwen9b-erased-reject_only.jsonl` | reject_only / erased | 360 | Table tab:natural reject cell: 91.39% success, 0 silent calls | revision `a8a3bfbc` |

The shuffled arm is **not** included. It reached 151 of 360 before the serving
engine exited and has not been rerun. An unfinished arm is not reported as a
measurement.

## Recomputation

Recomputed from these records, with no value taken from the manuscript:

- no-guard success on the erased view: **98.61%** (355/360), printed 98.6
- reject-only: **91.39%** (329/360), printed 91.4
- TypedLedger: **91.39%** (329/360), printed 91.4
- unguarded silent error: **37 silent calls over 1442 calls = 2.57%**, printed 2.6

The three success cells reproduce the printed values exactly at the precision the
table prints. The silent cell did not: the manuscript previously printed 2.4, which
is 37 over 1536, and 1536 is the *guarded* arms' call count. The column is labelled
`none` and the caption calls it the no-guard figure, so the denominator was wrong.
It now reads 2.6.

Paired on the task instance, n=360, episode-level binaries, exact two-sided McNemar
with 10,000 paired-bootstrap resamples:

- N1, silent error erased minus typed: -0.28 points, 95% CI [-1.67, +0.83], p=1.00,
  2 discordant episodes each way
- N1, success erased minus typed: +0.28 points, 95% CI [-0.83, +1.67], p=1.00
- N2, success TypedLedger minus reject-only: +0.00 points, CI [+0.00, +0.00],
  **0 discordant pairs in 360**, p=1.00. The two guards produce identical episode
  outcomes on every task.

## Provenance

- builder: `experiments/dispatch/builders/build_natural_name_core.py`,
  SHA-256 7fe3e14d07b23969d34a323974a042945ada23a7d9001c9dc2f2e42fd1459d7f
- natural-name task set, 1080 instances, 360 per view, 120 paired task instances:
  SHA-256 a5f2742957b834be2e71d74582612f845c92ce2f609c6d745b37e6c39629e925
- input dataset `artifacts/datasets/full.jsonl`:
  SHA-256 58e2e2218574f13e89a8d988fd78bd3e18c53347075ff676bbefafe689657f00
- serving arguments copied from the locked registry entry for `qwen35-9b` in
  `configs/models.json`, model_revision c202236235762e1c871ad0ccb60c8ee5ba337b9a,
  not chosen for this lane
- the four completed arms each carry that same revision in their metadata
