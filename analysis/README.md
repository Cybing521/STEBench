# Recomputation scripts

Three scripts, no third-party dependencies, all runnable from the package root
with the interpreter alone (Python 3.11+). They import the project's own
`stebench.statistics` and `stebench.metrics` rather than reimplementing the tests
and aggregates, so the numbers below are produced by the same routines the
preregistered analysis uses.

## Main-paper Table 1

```bash
python3 analysis/recompute_main_table.py --root .
```

Recomputes all nine columns for all seven model rows from the run transcripts in
`artifacts/runs/` and `rebuttal/runs/`, prints them, and compares each cell with
the value typeset in the paper. Exits non-zero on any disagreement. The Hermes
recovery cells deliberately use the matched rerun
(`evidence-hermes3-8b-*-a8a3bf`) rather than the earlier unpaired `supp-` lane;
the supplement's "Hermes Matched-Recovery Repair" section explains why.

## Paired tests for every reported delta

```bash
# from the exported per-episode outcomes, which cover every arm
python3 analysis/paired_tests.py --source csv
# or from the raw transcripts, for the lanes this package ships whole
python3 analysis/paired_tests.py --source jsonl --root .
```

Produces every cell of the supplement's three tables in "Paired Tests for Every
Reported Delta": exact McNemar tests and paired percentile-bootstrap 95%
intervals for the post-hoc model rows, the same-source component ablation, the
detector-fixed factorial, the ledger-by-schema cross table, the naming
single-factor contrasts, and the natural-name recovery pairs.

Both modes give identical output on the lanes both can see, and the csv mode is
the one to prefer here: the upload cap forced some post-hoc transcripts out of the
package (see the coverage section of `ARTIFACT-GUIDE.md`), and jsonl mode names
and skips those arms while csv mode reproduces all 58 contrasts. The csv mode reads
`artifacts/analysis/paired_outcomes.csv` (one row per arm and task pair) and
`artifacts/analysis/paired_arm_manifest.csv` (per-arm provenance fingerprints and
episode counts), which the jsonl mode regenerates with `--export DIR`. The csv
path exists so that the tables stay recomputable independently of which
transcripts a given package carries.

Pairing is fail-closed. A contrast is computed only over task pairs present in
both arms, and any arm pair disagreeing on source revision, dataset, model
registry, model configuration, serving configuration, or benchmark configuration
is flagged in the output instead of being pooled silently. The treatment itself
is recorded in `inference_config_hash`, which is reported rather than enforced.

The bootstrap runs 10,000 resamples in pure Python and takes roughly two minutes
for the full set of contrasts.

## Per-lane aggregates and provenance

```bash
python3 analysis/lane_aggregates.py --root . --output /tmp/lane_aggregates.csv
```

Writes one row per lane and schema condition with the numerators and denominators
behind every reported rate, plus the six provenance fingerprints, taking each row
from `stebench.metrics.aggregate_metrics` — the fail-closed routine that refuses
records with incomplete provenance and separates evidence classes so oracle and
fault-injection records cannot enter a scientific table.

The shipped `artifacts/analysis/lane_aggregates.csv` was written from the complete
run set before the package was thinned for upload, so it covers all 125 lanes of
the project, including those whose transcripts are absent here. Rerunning the
script against this package regenerates the rows for the lanes it carries.

## Figures and the depth model

`make_fig_depth_recovery.py` and `recompute_task_depth_glmm.R` at the package
root consume `artifacts/analysis/mixed_effects_calls.csv`; the GLMM script is the
only piece of the package that needs something beyond the standard library
(R with `lme4`).
