# Anonymous artifact — cold-start checklist

1. `uv sync` (or `pip install -e .`) from this directory.
2. Confirm `configs/models.json` is present; serving is optional for offline metric recomputation.
3. Recompute Table 1 / Table 2 style aggregates from `artifacts/runs/full-*-{primitive,reject-only,typed-ledger}*.jsonl`.
4. Redraw Figure 1 left panel: `python make_fig_depth_recovery.py artifacts/analysis/mixed_effects_calls.csv /tmp/fig.pdf`
5. Refit H2 GLMM: `Rscript recompute_task_depth_glmm.R artifacts/analysis/mixed_effects_calls.csv`
6. Do not redistribute with author-identifying paths; this package is for review only.

Locked claims (abstract): call-level deltas 95.0 / 46.2 / 11.8; restatement ≤2.4; reject-only E2E cap 20.8%; TypedLedger +25.0–26.9 on stronger models.
