# STEBench Research Protocol

**Protocol version:** 0.1  
**Date locked:** 2026-07-15  
**Target venue:** AAAI-27 Main Technical Track  
**Status:** implementation protocol; no model results yet

## 1. Research contract

### Main contribution

STEBench measures how erasing business-level semantic types into primitive JSON types affects multi-step LLM tool use, while TypedLedger tests whether type-guided value binding and explicit conversion improve task recovery beyond reject-only validation.

### Scope

The first submission covers only:

1. nominal identifier confusion, such as `CustomerID` versus `OrderID`; and
2. unit confusion within one physical dimension, implemented with mass units such
   as `Mass[gram]` versus `Mass[kilogram]`.

Temporal semantics, authorization, versions, confidence, general provenance, prompt injection, and multi-agent coordination are out of scope.

## 2. Research questions

- **RQ1:** Does primitive type erasure increase primitive-valid but semantic-invalid tool calls?
- **RQ2:** Does the effect increase with dependency depth and same-primitive connected distractors?
- **RQ3:** Do machine-readable semantic annotations or value restatement remove the effect?
- **RQ4:** Does TypedLedger improve end-to-end completion relative to reject-only validation?
- **RQ5:** Do the findings transfer to public real-schema-derived tool chains and unseen semantic labels?

## 3. Experimental units and factors

One experimental unit is a base executable DAG. Every base DAG yields three paired views:

- `erased`: primitive and structural JSON Schema only;
- `typed`: correct `x-semantic-type`, `x-dimension`, and `x-unit` annotations on
  initial values, tool inputs, and tool outputs;
- `shuffled`: consumer/tool-input contracts remain correct, while producer
  labels on initial values and tool outputs receive an occurrence-count-matched
  within-primitive/dimension derangement. This preserves the producer label
  inventory but breaks every true producer-consumer label edge.

The hidden tools, values, operations, goal, reference trace, depth, and
distractors must be byte-for-byte equivalent after the condition-derived
`task_id`, condition, and shuffled-label fields are removed.

### Core factorial design

| Factor | Levels |
|---|---|
| Family | nominal identifier, unit |
| Dependency depth | 2, 4, 6 |
| Connected distractors | 0, 2, 4 |
| Schema condition | erased, typed, shuffled |
| Runtime policy | primitive, reject-only, TypedLedger |

Variable restatement is a separate prompt ablation and must not alter the
executable graph. Description and domain-alias experiments are outside the
preregistered core.

## 4. Dataset allocation

### Infrastructure-only seeds

Seeds `0–59` are reserved for unit tests and generator debugging. They must never appear in a reported model result.

### Go/No-Go pilot

Use 60 base DAGs:

```text
2 families × 3 depths × 2 distractor levels (0 and 4) × 5 seeds = 60
```

Pilot seeds begin at `1000`. All three paired schema conditions are evaluated. Model identities, templates, decoding configuration, and policy versions are locked before inspecting aggregate outcomes.

### Full core benchmark

Use 360 base DAGs:

```text
2 families × 3 depths × 3 distractor levels × 20 seeds = 360
```

Full-test seeds begin at `2000`. The three paired views produce 1,080 benchmark instances before prompt and policy ablations.

### External validation

Build 50 manually audited chains from public BFCL or MCP tool definitions. Public signatures may be adapted into a deterministic local simulator, but every adaptation must record:

- source URL and license;
- original tool and field names;
- semantic-type mapping;
- simulator operation;
- reason the pair is same-primitive but different-semantics;
- one independent audit decision.

External chains are never used to tune the generator or recovery policy.

## 5. Model protocol

Use exactly three open-weight instruction models from different model families,
each in the 7B–20B range and each capable of tool-call formatting through a
local OpenAI-compatible server. Before pilot execution,
`configs/models.json` must be marked `locked` and must record each immutable
model revision, model family, parameter count, chat-template SHA-256,
quantization artifact and revision, serving-engine version and launch arguments,
and loopback endpoint. The complete registry is validated and hashed before any
output file is created; see `docs/model_registry.md`.

Default decoding:

- temperature `0`;
- one trajectory per task;
- fixed maximum tool turns;
- identical tool ordering and prompt content within each pair;
- no hidden chain-of-thought collection;
- all raw responses and tool calls retained.

Models may run sequentially. No commercial API result is required for the main evidence.
Remote inference is permitted only through a loopback SSH tunnel so the recorded
endpoint remains local and credentials never enter an artifact.

## 6. Runtime conditions

### Primitive

The environment checks only JSON primitive and structural validity. A primitive-valid semantic mismatch is executed and labelled `silent_semantic_error` when no runtime error is returned.

### Reject-only

The guard checks hidden value provenance against the expected semantic type. A mismatch is rejected with structured feedback, but the runtime does not select a replacement or insert a conversion.

### TypedLedger

TypedLedger may:

1. accept an exact semantic-type match;
2. select a unique observed value of the expected semantic type;
3. insert an explicit registered conversion when source and target share a dimension;
4. return a structured repair message;
5. refuse recovery when candidates are ambiguous or no registered conversion exists.

TypedLedger must never guess among multiple compatible values.

## 7. Outcomes

### Primary outcomes

- end-to-end task success;
- per-call semantic type error rate among primitive-valid calls;
- silent semantic error rate among primitive-valid calls.

Malformed JSON, unknown tools, structural failures, and primitive-invalid calls
are reported separately and never enter either semantic-error denominator.

### Secondary outcomes

- first semantic-error depth;
- downstream propagation length;
- recovery success after a rejected call;
- false rejection of a valid call;
- total tool calls;
- added latency and tokens.

### Evidence labels

- `model_evaluation`: actual trajectory from a declared model endpoint;
- `infrastructure_validation`: oracle, replay, fault-injection, or hand-written test agent.

Only `model_evaluation` records may support empirical claims in the paper.

## 8. Statistical plan

The task pair is the unit of pairing.

- Report paired differences with bootstrap 95% confidence intervals.
- Use two-sided exact McNemar tests for paired binary outcomes.
- Stratify results by model, family, depth, and distractor count.
- Correct the predeclared family of primary pairwise comparisons with Holm's method.
- Report absolute percentage-point differences, not only relative improvement.
- Preserve negative and null findings.

The planned primary comparisons are:

1. erased versus typed under primitive execution;
2. erased versus shuffled under primitive execution;
3. TypedLedger versus reject-only under erased schemas.

## 9. Go/No-Go decision

The thresholds below are internal project stopping rules, not scientific significance thresholds.

Proceed to the full benchmark only if all three locked model families produce a
complete, provenance-valid pilot and:

1. at least two models show at least an 8 percentage-point increase in the
   **call-level silent semantic error rate among primitive-valid calls** under
   erasure;
2. at least two models show an error increase with depth or distractor count;
3. TypedLedger improves end-to-end success by at least 10 percentage points over reject-only; and
4. TypedLedger false rejection remains at or below 3%.

If criteria 1 or 2 fail, stop the submission attempt. If criterion 3 fails, the method contribution is insufficient. If criterion 4 fails, repair the type mapping before any full run.

## 10. Validity controls

- Raw nominal values share the same lexical format across semantic types.
- Active raw values are unique so provenance is observable to the evaluator.
- Shuffled producer labels are deranged only within equal producer-occurrence
  count, primitive type, and physical dimension groups.
- Shuffled `x-unit` values follow the shuffled semantic label and cannot leak the gold unit.
- Tool order is a seed-deterministic uniform shuffle and is fixed within each
  pair. Accidental visible/reference alignment is recorded and stratified as a
  nuisance variable rather than prohibited.
- Initial-value display order is a pair-stable hash ordering; the true start
  value has no fixed display position.
- Public descriptions remain unchanged across paired schema conditions.
- Correct input and output contracts are serialized into the visible user
  payload, so models receive `x-*` fields even if a chat template strips unknown
  JSON Schema extensions from function definitions.
- Typed and Shuffled producer label multisets are exactly equal.
- The environment, not an LLM judge, determines tool and final-answer correctness.
- Generator-development and reported-test seeds are disjoint.

## 11. Reproducibility record

Every run artifact must include:

- source/protocol bundle SHA-256;
- exact task, condition-independent pair, complete dataset, and benchmark-config
  SHA-256 values;
- task `pair_id`, condition, and seed;
- model identifier, family, parameter count, and immutable revision;
- full model-registry, selected model-entry, policy-independent inference,
  chat-template, quantization, and serving-config SHA-256 values;
- runtime-policy version;
- loopback endpoint and one SHA-256 of the exact OpenAI-compatible request body
  for every model response;
- raw model response/message and every parsed tool call, including malformed raw
  arguments;
- timing and usage data;
- final evidence label.

Before computing any gate statistic, the implementation regenerates the pilot
from the locked benchmark config and checks every condition-specific task hash,
pair hash, dataset hash, model family, inference configuration, and global source
revision. It also reloads the locked model registry and recomputes the selected
entry, chat-template, quantization, serving, and policy-independent inference
hashes for every record. Any mismatch yields `INSUFFICIENT`; it is never
silently dropped.

AAAI-27 limits main content to seven pages and requires a reproducibility checklist. The current official deadlines are July 21, 2026 for abstracts, July 28 for full papers, and July 31 for supplementary material and code, all at 11:59 PM UTC-12: [AAAI-27 Main Technical Track](https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/).
