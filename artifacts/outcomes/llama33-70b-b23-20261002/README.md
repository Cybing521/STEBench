# Llama-3.3-70B scale check (B23)

Added 2026-10-08. This is the pre-specified non-confirmatory extension written in
`AMENDMENT-01-GT20B.md`, committed before any 70B episode existed. It is the row
Limitations previously described as "the one Table 1 row whose records the
artifact does not carry".

## Why the band was lifted instead of the protocol edited

The preregistered core is fixed at 7-20B by protocol, not by compute. Editing
`configs/benchmark.json` would destroy the meaning of the phrase "STEBench's
results", so the lane instead ran under `benchmark-posthoc-gt20b.json`, which is
byte-identical except for `model_protocol`. The consequence is visible in the
records: every arm here carries benchmark config hash **c6344bdb**, against
**dc788ed6** for every core lane. Families, depths, distractors, conditions,
seeds, decoding and the ten-turn budget are unchanged.

These records therefore never enter the Holm family of Table 1 and are never
called preregistered. They also join neither the capability fit, because 4-bit
weights are not bf16.

## Deviations, all reported with the result

- 4-bit AutoAWQ INT4 against the core's bf16
- one closed 70B model against the six open-weight families
- the model registry file for this lane is unrecoverable
- six reject-only episodes died on timeouts while TypedLedger had none

## Arms

| File | Policy / condition | n | success % |
|---|---|---:|---:|
{rows}

## What the paper claims from these records

Table 1 prints 70.7 / 43.6 / +27.1 for the call-level erased-typed gap and
70.8 / +25.0 / 3.3 for the episode-level contrast, then 31.4 typed success,
15.0 reject-only, 34.4 TypedLedger and +19.4.

Recomputed here with no value taken from the manuscript: typed success 31.39%
(113/360), reject-only 15.00% (54/360), TypedLedger 34.44% (124/360), so the
ledger advantage over reject-only is +19.44 points, matching the printed +19.4.
The episode-level erased-typed contrast is +25.0 and the shuffled cell is 1.11%
against erased 3.33%.

The manuscript reports this lane as confirming two of three predictions. The
third, that shuffled sits near erased rather than near typed, is not claimed as
supported: on this model the shuffled cell cannot order the views, and the
supplement says so rather than scoring it.
