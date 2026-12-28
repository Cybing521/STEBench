# Rebuttal-era evidence addendum (2026-07-26)

The tree beside this directory is the published artifact, pinned to source
revision `09ceffb7`. Every lane below ran under a different revision, so its
runs and the script that produced its source variant are kept here rather than
merged into `src/`. Apply a patch to a clean checkout of the published tree to
reconstruct the variant it names.

| Lane | Files | Rows/file | Source revision | Backs |
|---|---:|---:|---|---|
| `hermes-matched-repair` | 2 | 360 | `a8a3bfbc` | Table 1 Hermes reject-only / TypedLedger cells; supplement Hermes section |
| `b4-provenance-prompt` | 4 | 360 | `7c4b6252` | Section 6.5 provenance-prompt null; supplement B4 table |
| `b4-source-clean` | 4 | 360 | `7c4b6252`, `a8a3bfbc` | source-clean reruns behind the B4 and OLMo Typed+/Shuffled+Ledger cells |
| `component-factorial` | 16 | 360 | `6b3d1993` | Section 6.4 one-sentence summary; supplement 2^4 factorial table |
| `ledger-poisoning` | 2 | 360 | `6bc9399b` | Limitations fail-closed sentence; supplement poisoning section |
| `naming-single-factor` | 3 | 1080 | `cbd3f7ca` | Table 2 naming isolation and its same-revision opaque control |
| `temperature-sampling` | 4 | 1080 | `cbd3f7ca` | Limitations T=0.7 sentence; supplement sampling-sensitivity table |

## Per-file manifest

| Lane | File | Rows | Source revision |
|---|---|---:|---|
| `b4-provenance-prompt` | `rebuttal-b4-ministral3-14b-primitive-base-7c4b6252.jsonl` | 360 | `7c4b6252` |
| `b4-provenance-prompt` | `rebuttal-b4-ministral3-14b-primitive-provenance-7c4b6252.jsonl` | 360 | `7c4b6252` |
| `b4-provenance-prompt` | `rebuttal-b4-olmo3-7b-primitive-base-7c4b6252.jsonl` | 360 | `7c4b6252` |
| `b4-provenance-prompt` | `rebuttal-b4-olmo3-7b-primitive-provenance-7c4b6252.jsonl` | 360 | `7c4b6252` |
| `b4-source-clean` | `full-olmo3-7b-typed-ledger-shuffled-sourceclean-a8a3bf.jsonl` | 360 | `a8a3bfbc` |
| `b4-source-clean` | `full-olmo3-7b-typed-ledger-typed-sourceclean-a8a3bf.jsonl` | 360 | `a8a3bfbc` |
| `b4-source-clean` | `full-qwen35-9b-primitive-base-b4hash-sourceclean.jsonl` | 360 | `7c4b6252` |
| `b4-source-clean` | `full-qwen35-9b-primitive-provenance.jsonl` | 360 | `7c4b6252` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c0a0f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c0a0f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c0a1f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c0a1f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c1a0f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c1a0f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c1a1f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r0c1a1f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c0a0f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c0a0f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c0a1f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c0a1f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c1a0f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c1a0f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c1a1f0-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `component-factorial` | `rebuttal-factorial-ministral3-14b-r1c1a1f1-6b3d1993.jsonl` | 360 | `6b3d1993` |
| `hermes-matched-repair` | `evidence-hermes3-8b-reject-only-a8a3bf.jsonl` | 360 | `a8a3bfbc` |
| `hermes-matched-repair` | `evidence-hermes3-8b-typed-ledger-a8a3bf.jsonl` | 360 | `a8a3bfbc` |
| `ledger-poisoning` | `rebuttal-ledger-integrity-ministral3-14b-poisoned-6bc9399b.jsonl` | 360 | `6bc9399b` |
| `ledger-poisoning` | `rebuttal-ledger-integrity-ministral3-14b-trusted-6bc9399b.jsonl` | 360 | `6bc9399b` |
| `naming-single-factor` | `rebuttal-natural-names-ministral3-14b-primitive-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |
| `naming-single-factor` | `rebuttal-natural-names-olmo3-7b-primitive-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |
| `naming-single-factor` | `rebuttal-opaque-t0-ministral3-14b-primitive-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |
| `temperature-sampling` | `rebuttal-temp07-ministral3-14b-sample1-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |
| `temperature-sampling` | `rebuttal-temp07-ministral3-14b-sample2-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |
| `temperature-sampling` | `rebuttal-temp07-ministral3-14b-sample3-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |
| `temperature-sampling` | `rebuttal-temp07-olmo3-7b-sample1-cbd3f7ca.jsonl` | 1080 | `cbd3f7ca` |

## Patches

- `patches/apply_b4_provenance.py` -> lane `b4-provenance-prompt`
- `patches/apply_component_factorial.py` -> lane `component-factorial`
- `patches/apply_runtime_ledger_poisoning.py` -> lane `ledger-poisoning`
- `patches/apply_sampling_seed_offset.py` -> lane `temperature-sampling`
- `patches/build_natural_name_core.py` -> lane `naming-single-factor`
