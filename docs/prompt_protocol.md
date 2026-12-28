# Prompt and Tool-Exposure Protocol

## Fixed system instruction

The runner should use one fixed instruction across paired schema views:

> Complete the task by calling the provided tools. Make one tool call at a time, reuse exact values returned by prior tools, and stop only when the requested target value is available. Do not invent identifiers or numeric values.

The instruction must not mention semantic types, nominal types, unit safety, or the benchmark hypothesis.

## Initial values

Initial values are displayed as JSON with stable variable names and primitive
schemas. Erased values omit semantic annotations, Typed values carry gold
annotations, and Shuffled values carry producer-only deranged annotations. Raw
nominal identifiers use one shared lexical format across domains. Display order
is a deterministic hash order shared by the three views; it is not hidden-chain
order.

The user payload contains machine-readable `tool_input_contracts` and
`tool_output_contracts`. This deliberate redundancy handles OpenAI-compatible
interfaces that omit output schemas or filter unknown JSON Schema extensions in
a model-specific chat template. Ordinary contract fields stay fixed; only
`x-*` annotations vary by condition.

## Paired invariants

Within a `pair_id`, the following remain fixed:

- system instruction, task text, and every non-annotation user-payload field;
- initial-value ordering;
- raw values;
- tool ordering;
- tool descriptions;
- tool names and parameter names;
- target;
- maximum turns and decoding parameters.

Only semantic annotation fields and the condition-derived task identifier may
change across Erased, Typed, and Shuffled conditions.

## Prompt ablations

Prompt ablations are run separately from the core paired comparison:

1. `base`: the fixed instruction and opaque names used in the core benchmark;
2. `variable_restatement`: after each tool call, the runner restates all
   observed variable names and raw values without hidden gold types.

Description and domain-alias experiments are not part of the preregistered core
benchmark. If added later, they require separate labels and hypotheses.

The chosen variant is included in the policy-independent inference-config hash;
changing it across paired views or runtime policies invalidates the pilot gate.

## Output handling

- Store the raw assistant message before parsing.
- Execute only parsed tool calls that reference a provided tool.
- Treat malformed JSON separately from semantic errors.
- Do not infer an unexpressed call from prose.
- Do not expose hidden evaluator annotations in error messages except in reject-only and TypedLedger policy conditions.
