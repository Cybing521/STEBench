# Paper-to-code map

Every construct the paper names is implemented in one place. This table is the
index; it exists so that a reviewer can go from a claim in the paper to the code
that produces it without reading the whole tree. Symbols are given as
`module.symbol` under `src/stebench/`.

Source comments were deliberately left untouched when this map was written: the
`source_revision` fingerprint in every run record is a digest over
`src/stebench/*.py`, `configs/benchmark.json`, `docs/prompt_protocol.md`,
`docs/research_protocol.md`, `pyproject.toml`, and `uv.lock` (see
`runner.source_bundle_hash`). Annotating the sources would have changed that
digest and broken the link between the shipped code and the shipped transcripts,
so the mapping lives here instead.

## Problem formulation

| Paper construct | Implementation |
| --- | --- |
| Semantic type `sigma`, primitive projection `pi` | `types.SemanticType`, `types.PrimitiveType` |
| Erased / Typed / Shuffled public views | `generator.generate_task_triplet`, `generator._make_shuffled_labels` |
| Hidden dependency graph, producer/consumer pairing | `types.TaskInstance`, `generator._pair_id` |
| Silent semantic error (primitive-valid, semantically wrong) | `environment.ExecutionEnvironment`, `metrics.CallRecord.silent_error` |
| Downstream taint from an accepted wrong binding | `runner._consumed_taint`, `metrics.CallRecord` |

## STEBench construction

| Paper construct | Implementation |
| --- | --- |
| Nominal-identifier task family | `generator._generate_nominal` |
| Unit-confusion task family | `generator._generate_unit`, `generator._mass_type` |
| Connected same-primitive distractors | `generator._generate_nominal`, `generator._generate_unit` (distractor branches) |
| Opaque public tool and parameter names | `generator._OpaqueNamePool`, `generator._randomize_public_tools` |
| Executable reference trace and target check | `environment.execute_reference_trace`, `runner._target_matched` |
| Split generation and audit (infrastructure / pilot / full) | `dataset.generate_split`, `dataset.validate_split`, exposed as `stebench generate` / `validate` in `cli.py` |
| Canonical hashing of tasks, pairs, splits, configs | `dataset.canonical_sha256` and the `*_hash` helpers beside it |
| External split built from public tool chains | `external.build_external_tasks`, `external.validate_external_split`, `external.audit_external_split` |

## TypedLedger

| Paper construct | Implementation |
| --- | --- |
| Primitive (unguarded) policy | `policies.PrimitivePolicy` |
| Reject-only guard | `policies.RejectOnlyGuard` |
| Runtime ledger of value provenance | `typed_ledger.RuntimeLedger` |
| Unique safe rebinding | `typed_ledger.TypedLedger`, `policies.resolve_bindings` |
| Registered conversion insertion | `typed_ledger.RecoveryPlan`, `typed_ledger.execute_recovery_plan` |
| Ambiguity refusal | `typed_ledger.TypedLedger` (`DecisionKind.REJECT` paths) |
| Structured repair feedback | `policies.PolicyFeedback`, `runner._feedback_to_dict` |
| Proposition 1 (no silent acceptance) | `typed_ledger.accepted_calls_are_semantically_sound`; property tests in `tests/` |
| Proposition 2 (completion under correct labels) | `typed_ledger.execute_recovery_plan`; ablation arms B3/B5 in `scripts/run_ablation.sh` |

## Measurement and statistics

| Paper construct | Implementation |
| --- | --- |
| Call-level silent-error rate among primitive-valid calls | `metrics.aggregate_metrics` |
| Episode-level success and false rejection | `metrics.aggregate_metrics`, `metrics.RunRecord` |
| Evidence boundary (fail-closed aggregation) | `metrics.validate_scientific_record` |
| Exact McNemar test | `statistics.mcnemar_exact` |
| Paired percentile bootstrap | `statistics.paired_bootstrap_ci` |
| Holm correction | `statistics.holm_adjust` |
| Identity-checked pairing of two lanes | `statistics.align_run_records`, `statistics.compare_paired_run_records` |
| Preregistered pilot go/no-go gate | `runner.evaluate_pilot_gate`, `runner.PilotGateResult` |
| Six-fingerprint provenance record | `runner.ModelRunner`, `runner.source_bundle_hash`, `runner._stable_hash` |
| Turn budget (`max_tool_turns`) | `runner.ModelRunner` |
| Oracle replay / fault injection (validation only) | `runner.OracleReplay`, `runner.FaultInjection` |

## Reported tables and figures

| Paper object | Produced from |
| --- | --- |
| Table 1 (main results) | `artifacts/runs/full-*`, `supp-*`, `scale-*`, `rebuttal/runs/hermes-matched-repair/*` via `analysis/recompute_main_table.py` |
| Figure 1 left (recovery by task depth) | `artifacts/analysis/mixed_effects_calls.csv` via `make_fig_depth_recovery.py` |
| Task-depth GLMM (supplement) | same CSV via `recompute_task_depth_glmm.R` |
| Paired tests for every reported delta (supplement) | `analysis/paired_tests.py`, either from the run trees or from `artifacts/analysis/paired_outcomes.csv` |
| Cost and retry profile (supplement) | `artifacts/runs/full-*` token and rejection fields in `metrics.RunRecord` |
