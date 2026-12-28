#!/usr/bin/env python3
"""Add a detector-fixed four-factor TypedLedger component experiment.

Factors:
  r: unique-candidate rebinding
  c: explicit conversion insertion
  a: automatic recovery-plan execution
  f: detailed semantic feedback and candidate exposure

The semantic detector remains enabled in every cell. This is therefore a
factorial over recovery/control components, not a comparison to no detector.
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
LEDGER = PROJECT / "src/stebench/typed_ledger.py"
TEST = PROJECT / "tests/test_component_factorial.py"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def patch_ledger() -> None:
    text = LEDGER.read_text(encoding="utf-8")
    if "enable_rebind" in text:
        print("component-factorial ledger patch already active")
        return
    text = replace_once(
        text,
        '''        *,
        enable_conversion: bool = True,
        enable_repair: bool = True,
    ) -> None:
        self._conversion_tools = tuple(conversion_tools)
        self._enable_conversion = enable_conversion
        self._enable_repair = enable_repair
''',
        '''        *,
        enable_rebind: bool = True,
        enable_conversion: bool = True,
        enable_repair: bool = True,
    ) -> None:
        self._conversion_tools = tuple(conversion_tools)
        self._enable_rebind = enable_rebind
        self._enable_conversion = enable_conversion
        self._enable_repair = enable_repair
''',
        "TypedLedger component flags",
    )
    old_block = '''            exact_candidates = ledger.candidates(expected)
            if len(exact_candidates) == 1:
                candidate = exact_candidates[0]
                repaired[parameter.name] = candidate.name
                recovery_feedback.append(
                    PolicyFeedback(
                        code="safe_rebind",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=(candidate.name,),
                        message=(
                            f"Rebind '{parameter.name}' from '{record.name}' to the "
                            f"unique observed {expected.name} value '{candidate.name}'."
                        ),
                    )
                )
                continue
            if len(exact_candidates) > 1:
                names = tuple(candidate.name for candidate in exact_candidates)
                rejection_feedback.append(
                    PolicyFeedback(
                        code="ambiguous_semantic_candidates",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=names,
                        message=(
                            f"Multiple {expected.name} values could repair "
                            f"'{parameter.name}' ({', '.join(names)}); refusing to guess."
                        ),
                    )
                )
                continue
'''
    new_block = '''            exact_candidates = ledger.candidates(expected)
            if self._enable_rebind and len(exact_candidates) == 1:
                candidate = exact_candidates[0]
                repaired[parameter.name] = candidate.name
                recovery_feedback.append(
                    PolicyFeedback(
                        code="safe_rebind",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=(candidate.name,),
                        message=(
                            f"Rebind '{parameter.name}' from '{record.name}' to the "
                            f"unique observed {expected.name} value '{candidate.name}'."
                        ),
                    )
                )
                continue
            if self._enable_rebind and len(exact_candidates) > 1:
                names = tuple(candidate.name for candidate in exact_candidates)
                rejection_feedback.append(
                    PolicyFeedback(
                        code="ambiguous_semantic_candidates",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=names,
                        message=(
                            f"Multiple {expected.name} values could repair "
                            f"'{parameter.name}' ({', '.join(names)}); refusing to guess."
                        ),
                    )
                )
                continue
            if not self._enable_rebind and exact_candidates:
                names = tuple(candidate.name for candidate in exact_candidates)
                recovery_feedback.append(
                    PolicyFeedback(
                        code="candidate_rebind_disabled",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=names,
                        message=(
                            f"Observed {expected.name} candidates "
                            f"({', '.join(names)}), but rebinding is disabled."
                        ),
                    )
                )
'''
    text = replace_once(
        text,
        old_block,
        new_block,
        "unique-candidate rebinding branch",
    )
    LEDGER.write_text(text, encoding="utf-8")
    print(f"patched {LEDGER}")


def patch_runner() -> None:
    text = RUNNER.read_text(encoding="utf-8")
    if "TYPED_LEDGER_FACTORIAL_R0C0A0F0" in text:
        print("component-factorial runner patch already active")
        return

    factorial_enum = "".join(
        (
            f'    TYPED_LEDGER_FACTORIAL_R{r}C{c}A{a}F{f} = '
            f'"typed_ledger_factorial_r{r}c{c}a{a}f{f}"\n'
        )
        for r in (0, 1)
        for c in (0, 1)
        for a in (0, 1)
        for f in (0, 1)
    )
    text = replace_once(
        text,
        '    TYPED_LEDGER_NO_REPAIR = "typed_ledger_no_repair"\n',
        (
            '    TYPED_LEDGER_NO_REPAIR = "typed_ledger_no_repair"\n'
            + factorial_enum
        ),
        "factorial policy enum",
    )
    text = replace_once(
        text,
        'RUNTIME_POLICY_VERSION = "v1"\n',
        '''RUNTIME_POLICY_VERSION = "v1"
COMPONENT_FACTORIAL_PROTOCOL = "detector-fixed-r-c-a-f-v1"


@dataclass(frozen=True, slots=True)
class ComponentFactorial:
    enable_rebind: bool
    enable_conversion: bool
    enable_auto_execute: bool
    expose_feedback: bool


def component_factorial_for_policy(
    policy: RuntimePolicy,
) -> ComponentFactorial | None:
    prefix = "typed_ledger_factorial_"
    value = policy.value
    if not value.startswith(prefix):
        return None
    suffix = value.removeprefix(prefix)
    if len(suffix) != 8 or suffix[0::2] != "rcaf":
        raise ValueError(f"invalid component-factorial policy: {value}")
    bits = suffix[1::2]
    if any(bit not in "01" for bit in bits):
        raise ValueError(f"invalid component-factorial bits: {value}")
    return ComponentFactorial(*(bit == "1" for bit in bits))
''',
        "factorial protocol helpers",
    )
    text = replace_once(
        text,
        "        self.policy = RuntimePolicy(policy)\n",
        '''        self.policy = RuntimePolicy(policy)
        self.component_factorial = component_factorial_for_policy(self.policy)
''',
        "runner factorial state",
    )
    text = replace_once(
        text,
        '''                "trajectories_per_task": trajectories,
                "prompt_variant": self.prompt_variant.value,
''',
        '''                "trajectories_per_task": trajectories,
                "prompt_variant": self.prompt_variant.value,
                "component_factorial": (
                    asdict(self.component_factorial)
                    if self.component_factorial is not None
                    else None
                ),
''',
        "factorial inference hash",
    )
    text = replace_once(
        text,
        '''                        expose_semantic=self.policy not in (
                            RuntimePolicy.PRIMITIVE,
                        ),
''',
        '''                        expose_semantic=self.policy not in (
                            RuntimePolicy.PRIMITIVE,
                        ),
                        redact_details=(
                            self.component_factorial is not None
                            and not self.component_factorial.expose_feedback
                        ),
''',
        "rejection feedback factor",
    )
    recovery_feedback_line = (
        "                                _feedback_to_dict(item) "
        "for item in decision.feedback\n"
    )
    if text.count(recovery_feedback_line) != 2:
        raise SystemExit(
            "recovery feedback factor: expected two matches, found "
            f"{text.count(recovery_feedback_line)}"
        )
    text = text.replace(
        recovery_feedback_line,
        '''                                _feedback_to_dict(
                                    item,
                                    redact_details=(
                                        self.component_factorial is not None
                                        and not self.component_factorial.expose_feedback
                                    ),
                                )
                                for item in decision.feedback
''',
    )
    text = replace_once(
        text,
        '                "runtime_policy_version": RUNTIME_POLICY_VERSION,\n',
        '''                "runtime_policy_version": RUNTIME_POLICY_VERSION,
                "component_factorial_protocol": (
                    COMPONENT_FACTORIAL_PROTOCOL
                    if self.component_factorial is not None
                    else None
                ),
                "component_factorial": (
                    asdict(self.component_factorial)
                    if self.component_factorial is not None
                    else None
                ),
''',
        "factorial record metadata",
    )
    text = replace_once(
        text,
        '''        if self.policy is RuntimePolicy.TYPED_LEDGER_NO_CONV:
''',
        '''        if self.component_factorial is not None:
            return TypedLedger(
                self._conversion_tools(),
                enable_rebind=self.component_factorial.enable_rebind,
                enable_conversion=self.component_factorial.enable_conversion,
                enable_repair=self.component_factorial.enable_auto_execute,
            ).evaluate(tool, call, ledger)
        if self.policy is RuntimePolicy.TYPED_LEDGER_NO_CONV:
''',
        "factorial policy dispatch",
    )
    text = replace_once(
        text,
        '''def _feedback_to_dict(item, *, expose_semantic: bool = True) -> dict[str, Any]:
    return {
''',
        '''def _feedback_to_dict(
    item,
    *,
    expose_semantic: bool = True,
    redact_details: bool = False,
) -> dict[str, Any]:
    if redact_details:
        return {
            "code": "semantic_policy_intervention",
            "message": "The runtime semantic policy intervened on this tool call.",
            "parameter": None,
            "expected_type": None,
            "observed_type": None,
            "candidates": [],
        }
    return {
''',
        "feedback redaction helper",
    )
    RUNNER.write_text(text, encoding="utf-8")
    print(f"patched {RUNNER}")


def write_tests() -> None:
    TEST.write_text(
        '''"""Tests for detector-fixed TypedLedger component factorial."""

from stebench.policies import DecisionKind, PolicyFeedback
from stebench.runner import (
    RuntimePolicy,
    _feedback_to_dict,
    component_factorial_for_policy,
)
from stebench.typed_ledger import RuntimeLedger, TypedLedger
from stebench.types import (
    ParameterSpec,
    PrimitiveType,
    SemanticType,
    ToolCall,
    ToolSpec,
    ValueRecord,
)


def test_all_sixteen_component_cells_parse() -> None:
    parsed = []
    for r in (0, 1):
        for c in (0, 1):
            for a in (0, 1):
                for f in (0, 1):
                    policy = RuntimePolicy(
                        f"typed_ledger_factorial_r{r}c{c}a{a}f{f}"
                    )
                    cell = component_factorial_for_policy(policy)
                    assert cell is not None
                    assert (
                        cell.enable_rebind,
                        cell.enable_conversion,
                        cell.enable_auto_execute,
                        cell.expose_feedback,
                    ) == (bool(r), bool(c), bool(a), bool(f))
                    parsed.append(cell)
    assert len(parsed) == 16


def test_rebind_flag_changes_unique_candidate_decision() -> None:
    source_type = SemanticType("SourceID", PrimitiveType.STRING)
    target_type = SemanticType("TargetID", PrimitiveType.STRING)
    wrong = ValueRecord("wrong", "a", source_type, "initial")
    candidate = ValueRecord("candidate", "b", target_type, "initial")
    ledger = RuntimeLedger((wrong, candidate))
    tool = ToolSpec(
        name="consume",
        description="consume",
        parameters=(ParameterSpec("value", target_type),),
        output_name="result",
        output_type=target_type,
        operation="identity",
    )
    call = ToolCall("consume", {"value": "a"})
    enabled = TypedLedger(
        enable_rebind=True,
        enable_conversion=False,
        enable_repair=True,
    ).evaluate(tool, call, ledger)
    disabled = TypedLedger(
        enable_rebind=False,
        enable_conversion=False,
        enable_repair=True,
    ).evaluate(tool, call, ledger)
    assert enabled.kind is DecisionKind.RECOVER
    assert disabled.kind is DecisionKind.REJECT


def test_feedback_redaction_removes_type_and_candidates() -> None:
    source_type = SemanticType("SourceID", PrimitiveType.STRING)
    target_type = SemanticType("TargetID", PrimitiveType.STRING)
    item = PolicyFeedback(
        code="safe_rebind",
        message="sensitive typed detail",
        parameter="value",
        expected_type=target_type,
        observed_type=source_type,
        candidates=("candidate",),
    )
    payload = _feedback_to_dict(item, redact_details=True)
    assert payload["code"] == "semantic_policy_intervention"
    assert payload["expected_type"] is None
    assert payload["observed_type"] is None
    assert payload["candidates"] == []
    assert "sensitive" not in payload["message"]
''',
        encoding="utf-8",
    )
    print(f"wrote {TEST}")


def main() -> None:
    patch_ledger()
    patch_runner()
    write_tests()


if __name__ == "__main__":
    main()
