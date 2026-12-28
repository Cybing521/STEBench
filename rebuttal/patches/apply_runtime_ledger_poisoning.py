#!/usr/bin/env python3
"""Add a controlled runtime-ledger corruption policy to an isolated checkout.

The model-visible task and the executable environment remain unchanged. Only
the semantic labels held by TypedLedger are deterministically permuted within
primitive/dimension-compatible groups. The independent environment continues
to enforce the true hidden semantics, allowing a fail-closed safety audit.
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT = Path(
    os.environ.get(
        "STEBENCH_PROJECT_ROOT",
        "/WORKSPACE",
    )
)
RUNNER = PROJECT / "src/stebench/runner.py"
TEST = PROJECT / "tests/test_runtime_ledger_poisoning.py"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    text = RUNNER.read_text(encoding="utf-8")
    if "TYPED_LEDGER_POISONED" in text:
        text = text.replace(
            'RUNTIME_POLICY_VERSION = "v2-ledger-integrity-control"',
            'RUNTIME_POLICY_VERSION = "v1"',
        )
        RUNNER.write_text(text, encoding="utf-8")
        print("runtime-ledger poisoning patch already active; version gate normalized")
        return

    text = replace_once(
        text,
        "    ToolSpec,\n    ValueRecord,\n",
        "    ToolSpec,\n    SemanticType,\n    ValueRecord,\n",
        "SemanticType import",
    )
    text = replace_once(
        text,
        '    TYPED_LEDGER_NO_REPAIR = "typed_ledger_no_repair"\n',
        (
            '    TYPED_LEDGER_NO_REPAIR = "typed_ledger_no_repair"\n'
            '    TYPED_LEDGER_POISONED = "typed_ledger_poisoned"\n'
        ),
        "policy enum",
    )
    text = replace_once(
        text,
        'RUNTIME_POLICY_VERSION = "v1"\n',
        '''RUNTIME_POLICY_VERSION = "v1"
LEDGER_POISON_PROTOCOL = "within-primitive-dimension-derangement-v1"


def runtime_ledger_poison_map(
    task: TaskInstance,
) -> dict[str, SemanticType]:
    """Return a deterministic, no-fixed-point semantic-type permutation."""

    semantic_types: dict[str, SemanticType] = {}
    for record in task.initial_values:
        semantic_types[record.semantic_type.name] = record.semantic_type
    for tool in task.tools:
        semantic_types[tool.output_type.name] = tool.output_type
        for parameter in tool.parameters:
            semantic_types[parameter.semantic_type.name] = parameter.semantic_type

    groups: dict[tuple[str, str | None], list[SemanticType]] = {}
    for semantic_type in semantic_types.values():
        key = (semantic_type.primitive.value, semantic_type.dimension)
        groups.setdefault(key, []).append(semantic_type)

    mapping: dict[str, SemanticType] = {}
    for key, members in groups.items():
        members.sort(key=lambda item: item.name)
        if len(members) < 2:
            raise ValueError(
                f"{LEDGER_POISON_PROTOCOL} requires at least two types in {key}"
            )
        digest = hashlib.sha256(
            f"{LEDGER_POISON_PROTOCOL}|{task.pair_id}|{key}".encode("utf-8")
        ).digest()
        offset = 1 + int.from_bytes(digest[:8], "big") % (len(members) - 1)
        for index, source in enumerate(members):
            mapping[source.name] = members[(index + offset) % len(members)]

    if set(mapping) != set(semantic_types):
        raise AssertionError("ledger poison map does not cover all semantic types")
    if any(source == target.name for source, target in mapping.items()):
        raise AssertionError("ledger poison map contains a fixed point")
    return mapping


def poison_runtime_record(
    record: ValueRecord,
    mapping: Mapping[str, SemanticType],
) -> ValueRecord:
    """Relabel one policy-ledger record without changing name, value, or source."""

    if not mapping:
        return record
    target = mapping.get(record.semantic_type.name)
    if target is None:
        raise ValueError(
            f"semantic type {record.semantic_type.name} is absent from poison map"
        )
    return replace(record, semantic_type=target)
''',
        "policy version and helpers",
    )
    text = replace_once(
        text,
        "        self.policy = RuntimePolicy(policy)\n",
        '''        self.policy = RuntimePolicy(policy)
        self.runtime_ledger_integrity = (
            LEDGER_POISON_PROTOCOL
            if self.policy is RuntimePolicy.TYPED_LEDGER_POISONED
            else "trusted"
        )
        self._active_ledger_poison_map: dict[str, SemanticType] = {}
        self._active_ledger_poison_map_hash: str | None = None
''',
        "runner integrity state",
    )
    text = replace_once(
        text,
        '''                "trajectories_per_task": trajectories,
                "prompt_variant": self.prompt_variant.value,
''',
        '''                "trajectories_per_task": trajectories,
                "prompt_variant": self.prompt_variant.value,
                "runtime_ledger_integrity": self.runtime_ledger_integrity,
''',
        "inference hash integrity field",
    )
    text = replace_once(
        text,
        '''        environment = ExecutionEnvironment(task)
        ledger = RuntimeLedger(task.initial_values)
''',
        '''        environment = ExecutionEnvironment(task)
        self._active_ledger_poison_map = (
            runtime_ledger_poison_map(task)
            if self.policy is RuntimePolicy.TYPED_LEDGER_POISONED
            else {}
        )
        self._active_ledger_poison_map_hash = (
            _stable_hash(
                {
                    source: target.name
                    for source, target in self._active_ledger_poison_map.items()
                }
            )
            if self._active_ledger_poison_map
            else None
        )
        ledger = RuntimeLedger(
            self._runtime_ledger_record(record) for record in task.initial_values
        )
''',
        "runtime ledger construction",
    )
    text = replace_once(
        text,
        "                ledger.register(result.output)\n",
        "                ledger.register(self._runtime_ledger_record(result.output))\n",
        "normal output registration",
    )
    text = replace_once(
        text,
        "            ledger.register(runtime_record)\n",
        "            ledger.register(self._runtime_ledger_record(runtime_record))\n",
        "recovery output registration",
    )
    text = replace_once(
        text,
        '                "runtime_policy_version": RUNTIME_POLICY_VERSION,\n',
        '''                "runtime_policy_version": RUNTIME_POLICY_VERSION,
                "runtime_ledger_integrity": self.runtime_ledger_integrity,
                "runtime_ledger_poison_map_hash": (
                    self._active_ledger_poison_map_hash
                ),
''',
        "record integrity metadata",
    )
    text = replace_once(
        text,
        '''        if self.policy is RuntimePolicy.TYPED_LEDGER_NO_CONV:
''',
        '''        if self.policy is RuntimePolicy.TYPED_LEDGER_POISONED:
            return TypedLedger(self._conversion_tools()).evaluate(tool, call, ledger)
        if self.policy is RuntimePolicy.TYPED_LEDGER_NO_CONV:
''',
        "poisoned policy dispatch",
    )
    text = replace_once(
        text,
        '''    def _set_active_tools(self, tools: tuple[ToolSpec, ...]) -> None:
''',
        '''    def _runtime_ledger_record(self, record: ValueRecord) -> ValueRecord:
        return poison_runtime_record(record, self._active_ledger_poison_map)

    def _set_active_tools(self, tools: tuple[ToolSpec, ...]) -> None:
''',
        "runtime record helper",
    )

    RUNNER.write_text(text, encoding="utf-8")
    TEST.write_text(
        '''"""Tests for the controlled runtime-ledger corruption arm."""

from stebench.generator import generate_task_triplet
from stebench.runner import poison_runtime_record, runtime_ledger_poison_map


def _assert_derangement(family: str) -> None:
    task = generate_task_triplet(2000, family, 4, 2)[0]
    mapping = runtime_ledger_poison_map(task)
    observed = [
        *(record.semantic_type for record in task.initial_values),
        *(tool.output_type for tool in task.tools),
        *(
            parameter.semantic_type
            for tool in task.tools
            for parameter in tool.parameters
        ),
    ]
    assert set(mapping) == {item.name for item in observed}
    for semantic_type in observed:
        target = mapping[semantic_type.name]
        assert target.name != semantic_type.name
        assert target.primitive == semantic_type.primitive
        assert target.dimension == semantic_type.dimension

    record = task.initial_values[0]
    poisoned = poison_runtime_record(record, mapping)
    assert poisoned.name == record.name
    assert poisoned.value == record.value
    assert poisoned.source == record.source
    assert poisoned.semantic_type == mapping[record.semantic_type.name]


def test_nominal_runtime_ledger_poison_map_is_a_derangement() -> None:
    _assert_derangement("nominal_id")


def test_unit_runtime_ledger_poison_map_is_a_derangement() -> None:
    _assert_derangement("unit")
''',
        encoding="utf-8",
    )
    print(f"patched {RUNNER}")
    print(f"wrote {TEST}")


if __name__ == "__main__":
    main()
