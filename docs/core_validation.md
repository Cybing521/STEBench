# Core Validation Snapshot

**Validated:** 2026-07-15  
**Scope:** synthetic benchmark and runtime infrastructure only  
**Empirical model results:** none

## Release checks

| Check | Verified result |
|---|---:|
| Automated tests | 153 passed |
| Infrastructure split | 60 base / 180 condition views |
| Pilot split | 60 base / 180 condition views |
| Full split | 360 base / 1,080 condition views |
| Oracle replay | 180 / 180 passed |
| Fault probes | 180 / 180 detected the injected silent semantic error |
| Combined infrastructure records | 360 runs / 882 primitive-valid calls |
| Package smoke test | non-editable import and every CLI subcommand available |
| Dependency check | compatible |

The infrastructure aggregate has 180 intentionally injected semantic/silent
errors among 882 primitive-valid calls. Those records are labelled
`infrastructure_validation`; they are not model performance and must never be
reported as an empirical result.

## Adversarial checks

The final independent audit confirmed fail-closed rejection of:

- a fabricated model family that retained self-consistent record hashes;
- a `pair_id` attached to a different seed/task identity;
- model records without complete parsed-call transcripts;
- cross-policy inference configuration changes;
- model, source, task, pair, dataset, and registry provenance mismatches.

## Remaining evidence

`configs/models.json` intentionally remains `unlocked`. A real pilot cannot run
until it contains exactly three distinct 7B–20B model families with immutable
revisions and complete template/quantization/serving metadata. The 50-chain
public-schema external-validity set is also still pending. Neither missing item
is represented by placeholder data.
