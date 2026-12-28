# Anonymous artifact guide

This package holds the code, the generated benchmark, the run transcripts, and
the recomputation scripts behind the submission. It is a review artifact: it is
built from a whitelist, so working history and host-specific material are absent
by construction.

Nothing here needs a GPU or a network connection unless you want to produce new
model runs. Every number the paper and the supplement report that is listed in
the coverage table below can be recomputed offline with the standard library
alone; the one exception is the closed frontier lane of paper Section 6.5, which
ships nothing at all and is named under "What this package does not contain".
Two limits bear on size and the binding one is the smaller: the submission form's
artifact field caps this file at 25 MB, and the site accepts at most 50 MB for
any single upload. The 25 MB field is what constrained the packing, and it is
smaller than the 50 MB site limit, so pruning was driven by the field. The full
transcript set exceeds the field by an order of magnitude, so the
package ships full transcripts only for the nine lanes that main-paper Table 1
is recomputed from. Every other lane ships as a derived per-episode row under
`artifacts/outcomes/`, carrying the paired identifiers, the outcome, and the
per-call rejection, silent-error and recovery flags. The section on transcript
coverage below says exactly which lanes that affects and what remains checkable
for them. The five competitive-baseline lanes added for the model-repair arm
(`a10-*`) ship in the derived layer, including the serving-configuration hash
that the arm pairing depends on.

## Fastest path to checking the paper

```bash
# 1. the test suite (no dependencies beyond pytest)
uv sync --no-editable --extra dev --reinstall-package stebench
uv run --no-editable pytest

# 2. main-paper Table 1, recomputed from transcripts and compared cell by cell
#    with the values typeset in the paper
python3 analysis/recompute_main_table.py --root .

# 3. all 58 paired tests in the supplement's final section, from the exported
#    per-episode outcomes, so no transcript is required
python3 analysis/paired_tests.py --source csv

# 3b. the same tests recomputed from raw transcripts instead. In THIS package
#     this computes 0 of the 58: every contrast needs at least one lane whose
#     transcript was pruned, and the nine shipped transcripts are the three core
#     families, which back step 2 rather than these. The script says so and
#     points back at step 3, which is the mode the paper's numbers are checked
#     in. Kept because it is the mode to use in a full checkout.
python3 analysis/paired_tests.py --source jsonl

# 3c. aggregate outcomes and provenance for every lane of the project, including
#     the lanes whose transcripts are not shipped
column -s, -t artifacts/analysis/lane_aggregates.csv | less -S

# 4. Figure 1 left panel and the task-depth GLMM
python3 make_fig_depth_recovery.py artifacts/analysis/mixed_effects_calls.csv /tmp/fig.pdf
Rscript recompute_task_depth_glmm.R artifacts/analysis/mixed_effects_calls.csv
```

Steps 2 and 3 are self-checking: step 2 exits non-zero if any recomputed cell
disagrees with the paper, and step 3 prints a warning instead of a result
whenever two arms of a contrast fail to share the provenance fingerprints that
the pairing gate requires.

Step 2 covers Table 1's call-level silent-error columns, its end-to-end columns
and its two recovery columns. It does **not** compute the episode-level delta
column, which is the paper's confirmatory endpoint. That column comes from a
different lane; see the next section.

## Two lanes, two revisions, one number

The three preregistered families were run twice over the same 360 tasks and the
same dataset hash, at two source revisions. Which one a printed cell comes from
matters, because they do not agree:

| Lane | source revision | ships | episode-level erased-minus-typed |
| --- | --- | --- | --- |
| `rebuttal-opaque-t0-*-cbd3f7ca` | `cbd3f7cac3` | per-episode rows and aggregates only | **+86.4 / +19.7 / −6.1** — the printed, confirmatory values |
| `artifacts/runs/full-*-primitive.jsonl` | `09ceffb766` (Qwen) | whole transcripts | +85.0 / +20.6 / −6.1 |

The confirmatory triple is the `cbd3f7ca` lane, which is what
`paired_arm_manifest.csv` names for the `opaque-*` arms. Its transcripts are not
in this package, so the triple is checkable from the derived layer rather than
from transcripts:

```bash
python3 analysis/recompute_confirmatory.py
```

That reads `artifacts/analysis/paired_outcomes.csv`, and reports the point estimate,
the paired bootstrap interval and the exact McNemar p for all three families, then
exits non-zero if the manuscript and the records disagree. It runs at
`stebench.statistics`'s declared seed (`20260715`, 10,000 resamples) — the same
convention as `analysis/paired_tests.py` — so its intervals reproduce the main
text's to the digit. Use the declared seed: on n=360 paired binary outcomes every
endpoint lands on a 1/360 grid (0.28 pp), so a different seed shifts each endpoint
by a whole step.

The shorter snippet below computes the point estimates alone, from the same rows:

```bash
python3 - <<'EOF'
import csv, collections
rows = list(csv.DictReader(open("artifacts/analysis/paired_outcomes.csv")))
by = collections.defaultdict(dict)
for r in rows:
    model, arm = r["arm"].split("/", 1)
    by[(model, arm)][r["pair_id"]] = r["silent"] == "1"
for m in ("Qwen3.5-9B", "Ministral-3-14B", "OLMo-3-7B"):
    a, b = by[(m, "opaque-erased")], by[(m, "opaque-typed")]
    ids = sorted(set(a) & set(b))
    d = (sum(a[i] for i in ids) - sum(b[i] for i in ids)) / len(ids) * 100
    print(f"{m:16s} {d:+6.1f}")
EOF
```

`artifacts/analysis/lane_aggregates.csv` reports the same three numbers
independently, at the same definitions, under the same provenance fingerprints.
A reader who rebuilds the triple from `full-*-primitive.jsonl` instead will get
+85.0 / +20.6 / −6.1, which is the other revision and not an error in their
arithmetic.

## Transcript coverage under the 25 MB upload field

The complete transcript set compresses to about 80 MB. The binding constraint is
the 25 MB artifact field of the submission form, below the 50 MB the site accepts
for any single upload, so the packing script keeps whole every lane a main-paper
claim rests on and thins the supplement-only lanes to one representative family:

| Lane group | What ships |
| --- | --- |
| Core three families, six post-hoc families, 27B scale, restatement controls, Hermes matched repair, same-source component ablation | every transcript |
| External validity split | no transcript: derived per-episode rows only, under `artifacts/outcomes/ext-*.outcomes.jsonl` |
| Preregistered pilot | `artifacts/pilot/pilot-gate.json`, the recorded gate decision. The `pilot-combined.jsonl` union of the nine per-model pilot lanes (900 episodes) does **not** ship; the pilot's rates are in `artifacts/analysis/lane_aggregates.csv` under `pilot-*` rows. |
| Detector-fixed factorial | the seven of sixteen cells the supplement's paired tests contrast |
| Naming, natural-name recovery, ledger poisoning, self-validation, T=0.7 sampling, provenance-prompt arm | the Ministral family; the Qwen and OLMo transcripts of these lanes are not shipped |
| TypedLedger by schema condition | Ministral in `artifacts/runs/`, OLMo's reported cells in `rebuttal/runs/b4-source-clean/`; Qwen's two cross cells are not shipped |

Nothing reported becomes unverifiable as a result. Two derived files, both
written from the complete set before pruning, close the gap:

- `artifacts/analysis/lane_aggregates.csv` — 206 rows over all 125 lanes of the
  project, each row one lane under one schema condition, carrying the numerators
  and denominators behind every reported rate (calls, primitive-valid calls,
  silent errors, successes, rejections, false rejections, recovery attempts and
  successes, first-error depth, propagation length, tokens, latency) together
  with the six provenance fingerprints. Rows come from `aggregate_metrics`, the
  same fail-closed routine the paper's tables use, so a pruned lane's cells are
  checkable at the same definitions as a shipped one.
- `artifacts/analysis/paired_outcomes.csv` — the per-episode success and silent
  outcomes for every arm of all 58 contrasts, which is what `--source csv`
  consumes to reproduce the tests themselves.

What a pruned lane loses is the ability to re-derive its aggregate from raw model
output inside this package: the episode-level text, tool calls, and arguments for
those arms are absent. `analysis/lane_aggregates.py` is the script that produced
the table, so the full set reproduces it on release.

## Layout

| Path | Contents |
| --- | --- |
| `src/stebench/` | generator, executable environment, runtime policies, model client, registry, statistics, CLI |
| `tests/` | the automated suite (14 files, 107 test functions; the executed count is higher where cases are parametrised) |
| `configs/` | `benchmark.json`, the two locked model registries, chat templates, external tool chains |
| `docs/` | protocol, registry, serving, validation docs, and `paper-code-map.md` |
| `scripts/` | serving and run helpers used on the experiment host |
| `analysis/` | dependency-free recomputation scripts (see `analysis/README.md`) |
| `artifacts/datasets/` | the pinned full, pilot, and external splits |
| `artifacts/runs/` | the run transcripts behind main-paper Tables 1 and 2 |
| `artifacts/pilot/` | the combined pilot lane behind the go/no-go gate and the recorded decision |
| `artifacts/analysis/` | derived tables: per-lane aggregates and provenance, call-level records for the depth model, per-episode paired outcomes |
| `rebuttal/runs/` | one directory per post-hoc verification lane reported in the supplement, thinned as described above |
| `rebuttal/patches/` | the patch scripts that produced those lanes |
| `SHA256SUMS` | digest of every file in this package |

## Which files back which claim

`artifacts/runs/` holds exactly nine files, the three core families' primitive, reject-only and TypedLedger transcripts. Every other lane ships as a derived per-episode row under `artifacts/outcomes/`, named `<stem>.outcomes.jsonl`, or under `rebuttal/runs/`. Read this table's paths as they are written.

| Paper or supplement object | Files |
| --- | --- |
| Table 1, core three families, call-level and end-to-end columns | `artifacts/runs/full-{qwen35-9b,ministral3-14b,olmo3-7b}-*` |
| Table 1, core three families, episode-level silent-error delta (the confirmatory endpoint) | `artifacts/analysis/paired_outcomes.csv`, arms `<model>/opaque-erased` and `<model>/opaque-typed`, cross-checked against `artifacts/analysis/lane_aggregates.csv`, recomputed with `analysis/recompute_confirmatory.py` (deltas, intervals and p; fails closed against the printed values). The transcripts behind those arms (`rebuttal-opaque-t0-*-cbd3f7ca.jsonl`) are **not** shipped; see "Two lanes, two revisions" below. |
| Table 1, post-hoc families | `artifacts/outcomes/supp-{gemma4-12b,hermes3-8b,falcon3-10b}-*.outcomes.jsonl`, plus `rebuttal/runs/hermes-matched-repair/` for the Hermes recovery pair |
| Table 1, 27B scale row | `artifacts/outcomes/scale-qwen35-27b-*.outcomes.jsonl` |
| External validity | `artifacts/outcomes/ext-*.outcomes.jsonl` (9 derived per-episode files) and `configs/external_chains.json`. No `artifacts/runs/ext-*` exists: this lane was thinned, and its numbers rebuild from the derived layer. |
| Restatement control | `artifacts/outcomes/full-*-primitive-restatement.outcomes.jsonl` |
| Same-source component ablation (B3, B5) | `artifacts/outcomes/full-*-reject-only-samesource.outcomes.jsonl` and `artifacts/outcomes/full-*-typed-ledger-{samesource,no-conv,no-repair}.outcomes.jsonl`; only the TypedLedger arm has no-conv and no-repair variants |
| TypedLedger by schema condition | `artifacts/outcomes/full-*-typed-ledger-{typed,shuffled}.outcomes.jsonl` and `rebuttal/runs/b4-source-clean/` for OLMo's repaired cells |
| Detector-fixed factorial | `rebuttal/runs/component-factorial/` |
| Runtime-ledger poisoning | `rebuttal/runs/ledger-poisoning/` |
| Naming as a single factor | `rebuttal/runs/naming-single-factor/` |
| Recovery under natural names | `rebuttal/runs/natural-recovery/` |
| Reject-only turn budget | `rebuttal/runs/reject-budget/` |
| Prompt-side self-validation | `rebuttal/runs/self-validation/` |
| Sampling sensitivity at T=0.7 | `rebuttal/runs/temperature-sampling/` |
| Provenance-prompt arm (B4) | `rebuttal/runs/b4-provenance-prompt/` |
| Task-depth recovery model | `artifacts/analysis/mixed_effects_calls.csv` |
| Paired tests for every reported delta | `analysis/paired_tests.py` with `artifacts/analysis/paired_outcomes.csv` |
| Any reported rate whose lane is not shipped whole | `artifacts/analysis/lane_aggregates.csv` |

## Provenance

Every run record carries six fingerprints: task, dataset, configuration, model,
registry, and transcript. Aggregation and the pairing gate fail closed on any
mismatch, so a cross-revision or cross-registry mixture cannot enter a reported
contrast silently. Two checks you can run directly:

```bash
# run both of these from the stage root, the directory holding this guide
# the shipped source tree reproduces the source revision quoted in the supplement
python3 -c "import sys; sys.path.insert(0, 'src'); \
from stebench.runner import source_bundle_hash; print(source_bundle_hash()[:6])"

# the package is internally intact
shasum -a 256 -c SHA256SUMS    # or: sha256sum -c SHA256SUMS
```

The first command prints `a8a3bf`, the revision of the same-source ablation pack.
Lanes produced under earlier revisions of the same tree state their own
`source_revision` in every record, and the supplement's cost table lists the
surviving revision per reported cell.

## What this package does not contain

- **Raw transcripts for the thinned post-hoc lanes.** See the coverage section
  above for the list and for the aggregate and per-episode tables that stand in
  for them.
- **The closed frontier lane of paper Section 6.5.** Nothing at all backs it
  here: no transcript, no derived per-episode row, no aggregate row, and no
  mention in the coverage table above. A closed model cannot be redistributed
  under its terms, so its four statistics --- the erased--typed gap, the
  shuffled cell, and the two recovery contrasts --- rest on the authors' run
  record alone. `paper.tex` discloses the lane's scientific limits in
  Limitations; this is its absence from the package.
- **The Llama-3.3-70B row of Table 1.** Nothing at all backs it in this package:
  no transcript, no derived per-episode row, no aggregate. It was added as a
  pre-specified, non-confirmatory scale check and its three printed cells are
  reported on the strength of the run record only.
- **The 27B scale registry.** The scale lane's transcripts pin their registry by
  hash, but the registry file itself is not in the whitelist, so that hash cannot
  be recomputed from this package.
- **Model weights.** The open-weight checkpoints are pinned by revision and
  quantization artifact in the registries and must be fetched from their upstream
  sources under their own licences.
- **Working history.** Development logs, planning files, and reviewer-facing
  notes are excluded because they carry host- and author-identifying detail.
- **Host identity.** The serving-configuration hash pins the engine version and
  launch arguments but not the CPU, memory, distribution, or interpreter patch
  version, and it is identical for the two hosts used. The supplement's serving
  section states this explicitly.
- **Bit-level determinism across revisions or hosts.** Greedy decoding on this
  serving stack is not bit-stable across harness revisions; the paper reports
  which lanes share a revision instead of claiming reproducibility across them.

This package is for review only. Please do not redistribute it while the
submission is under review.

## Two stage directories

This package has two roots and a reviewer needs both.

`stage-20260724T085811Z/` is the main build: the generator, the harness, the
pilot and core transcripts, the per-lane outcome records, and the two derived
tables (`artifacts/analysis/paired_outcomes.csv`, `lane_aggregates.csv`).

`stage-20261001T000000Z/` is the later extension block, 22 lanes, all
`artifacts/runs/`. **`SHA256SUMS` covers this block too.** It used to list stage 1 only, so half
the package passed no checksum at all; it now covers all 195 files of both stages,
with this block's entries addressed relative to stage 1. One command checks
everything:

```bash
cd stage-20260724T085811Z && shasum -a 256 -c SHA256SUMS
```

`stage-20261001T000000Z/artifacts/runs/MANIFEST.json` is a note about why these
lanes exist, not a checksum list. It backs two results in the paper that the main build does
not carry:

- the two competence-scaling extension points, Qwen2.5-14B and Ministral-8B,
  reported in Section 6.2 and in the supplement's fit table;
- the rebuilt four-candidate two-agent draw, i.e. every Section 6.10 number,
  across Qwen3.5-27B, Qwen3.5-9B, Gemma-4-12B and Llama-3.1-8B, including the
  permuted-label conditions.

**Two generations of the two-agent draw ship here, and the earlier one is
superseded.** The `b11`, `b12` and `b14` lanes were built on a draw whose
`shuffled` arm is identical to its `typed` arm on every pair --- the label
permutation was omitted from those draws, which `stage-20261001T000000Z/artifacts/runs/MANIFEST.json`
states. Section 6.10 quotes the `b15`-`b18` lanes, which do apply the
permutation, and a reviewer who reads the `b14-*-faithful.jsonl` files named by
the rule below will compute a different and wrong number. Use `b15`-`b18` for
Section 6.10; the `b11`/`b12`/`b14` files are kept only so the rebuild is
auditable.

These lanes are not in `lane_aggregates.csv` or `paired_outcomes.csv`; they are
transcripts. To rebuild Section 6.10 or the competence fit, read them directly.
The file naming is uniform: `b<id>-<model>-<condition>-faithful.jsonl` carries
the measured records, and `b<id>-*-tasks.jsonl` carries the task set that
produced them.
