"""Regenerate fig_depth_recovery.pdf from run artifacts.

Left panel: call-level silent-error rate by designed task dependency depth
(erased condition), computed from artifacts/analysis/mixed_effects_calls.csv.
The CSV's ``depth`` column is attempted tool-node depth, so task depth is
recovered independently from the paired task identifier (d2/d4/d6).
Right panel: end-to-end success under reject-only vs TypedLedger (erased),
read from a JSON sidecar or (fallback) the inline TABLE_VALUES constant
whose provenance is Tables 2 and 4 of the paper.

Usage:
    python make_fig_depth_recovery.py \
        [path/to/mixed_effects_calls.csv] [path/to/output.pdf] \
        [--right-panel path/to/right_panel_values.json]

If no argument is given, defaults to ../artifacts/analysis/mixed_effects_calls.csv
relative to this script's directory. The output defaults to
fig_depth_recovery.pdf beside this script.

The optional --right-panel JSON should be a list of objects:
  [{"model": "Qwen3.5-9B", "reject_only": 20.8, "typed_ledger": 45.8}, ...]
Set "typed_ledger" to null for missing cells.
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType (Type 42) fonts in PDF
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
    }
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CSV = os.path.join(
    _SCRIPT_DIR, os.pardir,
    "artifacts", "analysis", "mixed_effects_calls.csv",
)

# --- Parse arguments (positional + optional --right-panel) ---
_positional = []
_right_panel_path = None
_args = sys.argv[1:]
while _args:
    if _args[0] == "--right-panel" and len(_args) > 1:
        _right_panel_path = _args[1]
        _args = _args[2:]
    else:
        _positional.append(_args[0])
        _args = _args[1:]

CSV = _positional[0] if len(_positional) > 0 else os.path.normpath(_DEFAULT_CSV)
OUTPUT = (
    _positional[1]
    if len(_positional) > 1
    else os.path.join(_SCRIPT_DIR, "fig_depth_recovery.pdf")
)

LABELS = {"qwen35-9b": "Qwen3.5-9B", "ministral3-14b": "Ministral-3-14B", "olmo3-7b": "OLMo-3-7B"}
COLORS = {"qwen35-9b": "#0072B2", "ministral3-14b": "#D55E00", "olmo3-7b": "#009E73"}
MARKERS = {"qwen35-9b": "o", "ministral3-14b": "s", "olmo3-7b": "^"}
MODELS = ["qwen35-9b", "ministral3-14b", "olmo3-7b"]
TASK_DEPTHS = [2, 4, 6]


def task_depth(pair_id: str) -> int:
    """Recover the preregistered task maximum depth from its paired ID."""
    match = re.search(r"-d(2|4|6)-", pair_id)
    if match is None:
        raise ValueError(f"cannot recover task depth from pair_id={pair_id!r}")
    return int(match.group(1))


counts = defaultdict(lambda: [0, 0])  # (model, task depth) -> [silent, total]
with open(CSV, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    required = {"model", "pair_id", "depth", "silent_error"}
    missing = required.difference(reader.fieldnames or [])
    if missing:
        raise ValueError(f"missing required CSV columns: {sorted(missing)}")
    for row in reader:
        if row["model"] not in LABELS:
            raise ValueError(f"unexpected model in source table: {row['model']!r}")
        key = (row["model"], task_depth(row["pair_id"]))
        counts[key][1] += 1
        counts[key][0] += int(row["silent_error"])

for model in MODELS:
    for depth in TASK_DEPTHS:
        if counts[(model, depth)][1] == 0:
            raise ValueError(f"empty task-depth cell for {model}, depth={depth}")

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(7.0, 2.35),
    dpi=300,
    constrained_layout=True,
    gridspec_kw={"width_ratios": [1.0, 1.25]},
)

# Qwen is near ceiling under erasure and is excluded from the post-hoc slope
# model (complete separation). Plot it grayed-out / descriptive only so readers
# do not infer a comparable depth slope.
for model in MODELS:
    rates = [
        100.0 * counts[(model, depth)][0] / counts[(model, depth)][1]
        for depth in TASK_DEPTHS
    ]
    is_ceiling = model == "qwen35-9b"
    ax1.plot(
        TASK_DEPTHS,
        rates,
        linestyle=":" if is_ceiling else "--",
        linewidth=1.0,
        marker=MARKERS[model],
        markersize=7,
        color="#BBBBBB" if is_ceiling else COLORS[model],
        alpha=0.85 if is_ceiling else 1.0,
        zorder=1 if is_ceiling else 2,
        label=(
            f"{LABELS[model]} (ceiling)"
            if is_ceiling
            else LABELS[model]
        ),
    )

ax1.set_xlabel("Task dependency depth")
ax1.set_ylabel("Call-level silent-error rate (%)")
ax1.set_xticks(TASK_DEPTHS)
ax1.set_xlim(1.5, 6.5)
ax1.set_ylim(0, 105)
ax1.legend(loc="lower right", fontsize=6)
ax1.grid(axis="y", alpha=0.3)

# Provenance: Tables 2 (core) and 4 (supplementary) of paper.tex.
# These are fallback values; prefer --right-panel JSON for full traceability.
_TABLE_VALUES = [
    ("Qwen3.5-9B", 20.8, 45.8),
    ("Ministral-3-14B", 8.9, 35.8),
    ("OLMo-3-7B", 5.0, 10.0),
    ("Gemma-4-12B", 21.7, 49.2),
    ("Hermes-3-8B", 3.6, None),
    ("Falcon3-10B", 0.0, 3.9),
]

if _right_panel_path is not None:
    with open(_right_panel_path, encoding="utf-8") as _f:
        _rp = json.load(_f)
    models = [(r["model"], r["reject_only"], r.get("typed_ledger")) for r in _rp]
    print(f"right-panel values loaded from {_right_panel_path}")
else:
    models = _TABLE_VALUES
x = range(len(models))
w = 0.38
ax2.bar(
    [i - w / 2 for i in x],
    [m[1] for m in models],
    width=w,
    color="#999999",
    label="Reject-only",
)
ledger_x = [i + w / 2 for i, m in zip(x, models) if m[2] is not None]
ledger_y = [m[2] for m in models if m[2] is not None]
ax2.bar(ledger_x, ledger_y, width=w, color="#1f77b4", label="TypedLedger")
hermes_i = [i for i, m in enumerate(models) if m[2] is None][0]
ax2.text(hermes_i + w / 2, 1.2, "N/A", ha="center", va="bottom", fontsize=7)
ax2.set_xticks(list(x))
ax2.set_xticklabels([m[0] for m in models], rotation=24, ha="right")
ax2.set_ylabel("End-to-end success (%)")
ax2.set_ylim(0, 55)
ax2.legend(loc="upper right")
ax2.grid(axis="y", alpha=0.3)

try:
    qa_dir = os.path.expanduser("~/.agents/skills/cross-model-verify/scripts")
    if qa_dir not in sys.path:
        sys.path.insert(0, qa_dir)
    from figure_qa import qa_check
    qa_report = qa_check(fig)
    print("figure QA:", json.dumps(qa_report, ensure_ascii=False))
    if not qa_report["ok"]:
        raise RuntimeError("figure QA found a high-severity defect")
except ImportError:
    print("figure_qa not available; skipping QA check")

fig.savefig(OUTPUT)
print("task-depth rates:")
for model in MODELS:
    for depth in TASK_DEPTHS:
        silent, total = counts[(model, depth)]
        print(model, depth, f"{100.0 * silent / total:.1f}", f"({silent}/{total})")
print("wrote", OUTPUT)
