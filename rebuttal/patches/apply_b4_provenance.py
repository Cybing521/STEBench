#!/usr/bin/env python3
"""Apply B4 provenance prompt-variant patch in-place (idempotent).

MUST only be applied AFTER all a8a3bf same-source / ablation arms finish:
changing prompts.py + docs/prompt_protocol.md changes source_bundle_hash().

Adds PromptVariant.PROVENANCE with a frozen system-instruction addendum that
asks the model to track value provenance / intended role before binding
arguments. Does not change tool-result payloads (unlike variable_restatement).
"""
from __future__ import annotations

import os
from pathlib import Path

# Lives at experiments/dispatch/patch/apply_b4_provenance.py in the paper repo.
# On GPU hosts, also accept the standard stebench project layout.
CANDIDATES = [
    Path("/WORKSPACE"),
    Path("/WORKSPACE"),
    Path(__file__).resolve().parents[3] / "semantic-type-erasure",
]


def project_root() -> Path:
    explicit = os.environ.get("STEBENCH_PROJECT_ROOT")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if (path / "src/stebench/prompts.py").exists():
            return path
        raise SystemExit(
            f"STEBENCH_PROJECT_ROOT does not contain STEBench sources: {path}"
        )
    for path in CANDIDATES:
        if (path / "src/stebench/prompts.py").exists():
            return path
    raise SystemExit("stebench project root not found")


PROVENANCE_BLOCK = '''PROVENANCE_SYSTEM_INSTRUCTION = (
    SYSTEM_INSTRUCTION
    + " For every available value and every tool result, track its provenance "
    "(which initial input or tool produced it) and the semantic role that value "
    "is intended to fill before binding it as a tool argument. Do not bind a "
    "value to a parameter unless its provenance matches the parameter's "
    "expected role; if the public schema lacks role labels, infer roles only "
    "from provenance and the tool/output contracts in the user message."
)


'''


def patch_prompts(path: Path) -> None:
    text = path.read_text()
    if "PROVENANCE = \"provenance\"" in text or "PROVENANCE = 'provenance'" in text:
        print("[b4] prompts.py already patched")
        return
    if "VARIABLE_RESTATEMENT = \"variable_restatement\"" not in text:
        raise SystemExit("unexpected prompts.py: missing VARIABLE_RESTATEMENT")

    text = text.replace(
        'class PromptVariant(StrEnum):\n    BASE = "base"\n    VARIABLE_RESTATEMENT = "variable_restatement"\n',
        'class PromptVariant(StrEnum):\n    BASE = "base"\n    VARIABLE_RESTATEMENT = "variable_restatement"\n'
        '    PROVENANCE = "provenance"\n',
        1,
    )
    text = text.replace(
        ')\n\n\nclass PromptVariant(StrEnum):',
        ')\n\n\n' + PROVENANCE_BLOCK + 'class PromptVariant(StrEnum):',
        1,
    )
    # initial_messages signature + system content
    old_sig = "def initial_messages(task: TaskInstance) -> list[dict[str, Any]]:"
    new_sig = (
        "def initial_messages(\n"
        "    task: TaskInstance,\n"
        "    variant: PromptVariant = PromptVariant.BASE,\n"
        ") -> list[dict[str, Any]]:"
    )
    if old_sig not in text:
        raise SystemExit("unexpected prompts.py: initial_messages signature")
    text = text.replace(old_sig, new_sig, 1)

    old_return = '''    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]'''
    new_return = '''    system = (
        PROVENANCE_SYSTEM_INSTRUCTION
        if variant is PromptVariant.PROVENANCE
        else SYSTEM_INSTRUCTION
    )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]'''
    if old_return not in text:
        raise SystemExit("unexpected prompts.py: initial_messages return block")
    text = text.replace(old_return, new_return, 1)
    path.write_text(text)
    print("[b4] patched prompts.py")


def patch_runner(path: Path) -> None:
    text = path.read_text()
    if "initial_messages(task, self.prompt_variant)" in text:
        print("[b4] runner.py already patched")
        return
    count = text.count("messages = initial_messages(task)")
    if count < 1:
        raise SystemExit("unexpected runner.py: initial_messages call missing")
    text = text.replace(
        "messages = initial_messages(task)",
        "messages = initial_messages(task, self.prompt_variant)",
    )
    # Pilot gate must keep hashing the base prompt only.
    text = text.replace(
        "initial_messages(expected_task)\n",
        "initial_messages(expected_task, PromptVariant.BASE)\n",
    )
    path.write_text(text)
    print("[b4] patched runner.py")


def patch_docs(path: Path) -> None:
    text = path.read_text()
    if "`provenance`:" in text:
        print("[b4] prompt_protocol.md already patched")
        return
    needle = (
        "2. `variable_restatement`: after each tool call, the runner restates all\n"
        "   observed variable names and raw values without hidden gold types.\n"
    )
    if needle not in text:
        raise SystemExit("unexpected prompt_protocol.md ablation section")
    insert = (
        needle
        + "3. `provenance`: fixed system-instruction addendum that asks the model\n"
        "   to track each value's provenance and intended semantic role before\n"
        "   binding arguments; tool-result payloads stay identical to `base`.\n"
        "   Text is frozen in `PROVENANCE_SYSTEM_INSTRUCTION` (no per-run edits).\n"
    )
    path.write_text(text.replace(needle, insert, 1))
    print("[b4] patched docs/prompt_protocol.md")


def patch_tests(path: Path) -> None:
    text = path.read_text()
    if "test_provenance_changes_system_instruction_only" in text:
        print("[b4] test_prompts.py already patched")
        return
    addition = '''

def test_provenance_changes_system_instruction_only() -> None:
    erased = _task(SchemaCondition.ERASED)
    base = initial_messages(erased, PromptVariant.BASE)
    prov = initial_messages(erased, PromptVariant.PROVENANCE)

    assert base[0]["role"] == "system"
    assert "provenance" in prov[0]["content"].lower()
    assert base[0]["content"] != prov[0]["content"]
    # User payload (tools/values) must stay identical to base.
    assert base[1]["content"] == prov[1]["content"]


def test_provenance_tool_result_matches_base() -> None:
    record = _task(SchemaCondition.ERASED).initial_values[0]
    kwargs = dict(
        tool_call_id="call-1",
        tool_name="resolve",
        output_name="result",
        output_value="92837465",
        observed_values=(record,),
    )
    base = tool_result_message(**kwargs, variant=PromptVariant.BASE)
    prov = tool_result_message(**kwargs, variant=PromptVariant.PROVENANCE)
    assert base == prov
'''
    path.write_text(text + addition)
    print("[b4] patched tests/test_prompts.py")


def main() -> None:
    root = project_root()
    print(f"[b4] project={root}")
    patch_prompts(root / "src/stebench/prompts.py")
    patch_runner(root / "src/stebench/runner.py")
    patch_docs(root / "docs/prompt_protocol.md")
    patch_tests(root / "tests/test_prompts.py")
    print("[b4] apply complete — reinstall/pytest before running experiments")


if __name__ == "__main__":
    main()
