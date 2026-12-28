# Two-agent episode records: what is measured and what is derived

The two files here are `b6-multiagent-results.jsonl` (Qwen3.5-27B, dense) and
`b6-multiagent-results-30b.jsonl` (Qwen3-30B-A3B, mixture-of-experts). Each has
1350 records: 150 task pairs x 3 views x 3 arms.

## Read this before using the guard arms

**450 records are a model call. 900 are not.**

A record is a model call only when `arm == "primitive"`. Those records carry
`chose_correct_entry`, the consumer agent's actual choice among four
same-primitive ledger entries, and every measured rate in the paper comes from
them: 55.3 percent under declared types, 18.0 and 17.3 percent when erased,
with 82.0 and 82.7 percent of erased episodes dispatching a wrong entry with no
error raised.

The other 900 records carry `"arm_outcome_derived": true`. Their outcomes are a
deterministic function of the primitive record and of what the ledger view
exposes:

- `reject_only` refuses, so it completes nothing, in every view
- `typedledger` rebinds the entry whose declared type matches the parameter,
  and refuses when the view is erased and nothing is declared

No model was called for these, so their rates are not measurements. A typed
runtime that completes every task where the ledger declares a matching type, and
none where it does not, is the guard's specification, not an observed margin.
The paper states this, and the supplement carries the contingency table.

## The two earlier scoring bugs

`*.raw-scored.jsonl` are the original files, kept for transparency. Two of their
three arms were scored wrongly and both are now corrected in the shipped files.

1. **reject-only recorded success whenever the consumer's own call happened to be
   right.** All 450 cells therefore agreed with the primitive arm, which is
   impossible for a runtime that refuses. Now 0 percent in every view.
2. **The typed runtime looked up the ground-truth `parameter_type_name`.** The
   runtime does not have the ground truth under erasure, so this scored the
   erased view at 100 percent, where the paper reports 0. Now derived from the
   declared ledger labels only.

Neither bug affected a measured number. Both affected the guard arms only,
which is why the primitive rates in the paper are unchanged.

## Regenerating

`b6_emit_faithful.py` recomputes the derived records from the raw-scored files.
It makes no model call, so it is cheap and deterministic: the same input files
give byte-identical output.

## These files are the superseded draw

The records here are the first two-agent draw: a mixed candidate count of one,
two and four per pair, which puts an uninformed chooser at 63.3 percent rather
than 25.0. On that draw the typed condition scored *below* that uninformed
baseline, so the draw was rebuilt with exactly four same-primitive candidates
per pair and every arm was re-run under its documented rule.

**The paper reports the rebuilt draw, not these files.** On the rebuilt draw
four models bind the matching entry 46.0 to 55.3 percent under declared types,
10.7 to 14.0 percent when erased, and 0.0 percent under permuted labels, against
a 25.0 percent chance floor. Those four runs ship in the second stage
directory, `stage-20261001T000000Z/artifacts/runs/` (b11, b12, b14-qwen,
b14-gemma, b15-gemma, b16-qwen, b17-llama, b18-qwen9b); the two files here are
kept because they are the record of how the two scoring bugs above were found
and fixed. That stage also holds the two competence-scaling extension points
(b7-qwen25-14b and b7-ministral8b).

Two consequences a reader should carry. The per-task contingency in these files
(83 correct, 67 neither under both true and permuted labels) belongs to the
mixed draw and does not transfer. And the +92.2 / +22.8 / +6.4 single-agent
contrast quoted above is the Table 1 build; the same contrast computed on the
same-revision opaque control build the paper's confirmatory statistics use is
+93.1 / +22.5 / +6.4.

With four candidates, chance is 25.0 percent, so 55.3 is about thirty points
above guessing and 18.0 is below it. The erasure contrast is paired and excludes
zero, but the absolute rates are a four-way choice and are not competence.
