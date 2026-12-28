# Cold-start verification (2026-07-24, Apple Silicon host)

Performed outside the experiment servers on a freshly unpacked anonymous zip.

| Check | Result | Match paper? |
|---|---|---|
| `uv sync` | OK (stebench 0.1.0, CPython 3.12) | — |
| Table 1 call-level silent / E2E | 99.7/4.7/+95.0/94.5/0.0/93.9; 87.1/40.9/+46.2/88.1/5.8/24.7; 72.4/60.5/+11.8/85.1/5.0/7.5 | YES |
| Table 2 Reject/Ledger E2E | Qwen 20.8/45.8; Ministral 8.9/35.8; OLMo v2 5.0/10.0 | YES |
| Figure 1 redraw | `make_fig_depth_recovery.py` wrote PDF; QA ok | YES (rates) |
| H2 GLMM | Ministral depth OR 1.9026 p=8.67e-6; distractor OR 2.564 p=1.45e-8; OLMo×depth p=0.151; OLMo slopes 1.437/1.575 | YES |

**Fix applied during verification:** `artifacts/analysis/mixed_effects_calls.csv` must include columns `task_id,distractor_count` (not the 4-column stripped export). This file in the package was replaced with the full 7-column table used by `recompute_task_depth_glmm.R`.
