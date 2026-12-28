#!/usr/bin/env python3
"""Add a frozen request-seed offset for post-hoc multi-sample runs.

The task seed continues to identify the benchmark instance. The optional
``decoding.request_seed_offset`` changes only the model-request seed and is
included in both the inference hash and record metadata. This makes repeated
temperature runs task-paired while keeping their stochastic samples distinct.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    explicit = os.environ.get("STEBENCH_PROJECT_ROOT")
    if not explicit:
        raise SystemExit("STEBENCH_PROJECT_ROOT is required")
    root = Path(explicit).expanduser().resolve()
    if not (root / "src/stebench/runner.py").exists():
        raise SystemExit(f"STEBench runner not found under {root}")
    return root


def patch_runner(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if "self.request_seed_offset" in text:
        print("[sampling] runner.py already patched")
        return

    temperature_line = (
        '        self.temperature = float(benchmark_config["decoding"]["temperature"])\n'
    )
    if text.count(temperature_line) != 1:
        raise SystemExit("unexpected runner.py temperature assignment")
    offset_block = temperature_line + (
        '        raw_seed_offset = benchmark_config["decoding"].get(\n'
        '            "request_seed_offset", 0\n'
        "        )\n"
        "        if isinstance(raw_seed_offset, bool) or not isinstance(\n"
        "            raw_seed_offset, int\n"
        "        ):\n"
        '            raise ValueError("decoding.request_seed_offset must be an integer")\n'
        "        self.request_seed_offset = raw_seed_offset\n"
    )
    text = text.replace(temperature_line, offset_block, 1)

    hash_line = '                "temperature": self.temperature,\n'
    if text.count(hash_line) != 1:
        raise SystemExit("unexpected runner.py inference hash block")
    text = text.replace(
        hash_line,
        hash_line
        + '                "request_seed_offset": self.request_seed_offset,\n',
        1,
    )

    hashed_request_seed = (
        "                        temperature=self.temperature,\n"
        "                        seed=task.seed,\n"
        '                        tool_choice="auto",\n'
    )
    hashed_request_seed_with_offset = (
        "                        temperature=self.temperature,\n"
        "                        seed=task.seed + self.request_seed_offset,\n"
        '                        tool_choice="auto",\n'
    )
    client_request_seed = (
        "                    temperature=self.temperature,\n"
        "                    seed=task.seed,\n"
        '                    tool_choice="auto",\n'
    )
    client_request_seed_with_offset = (
        "                    temperature=self.temperature,\n"
        "                    seed=task.seed + self.request_seed_offset,\n"
        '                    tool_choice="auto",\n'
    )
    if text.count(hashed_request_seed) != 1:
        raise SystemExit("unexpected hashed-request seed call site")
    if text.count(client_request_seed) != 1:
        raise SystemExit("unexpected client-request seed call site")
    text = text.replace(
        hashed_request_seed, hashed_request_seed_with_offset, 1
    )
    text = text.replace(
        client_request_seed, client_request_seed_with_offset, 1
    )

    metadata_line = (
        '                "inference_config_hash": self.inference_config_hash,\n'
    )
    if text.count(metadata_line) != 1:
        raise SystemExit("unexpected runner.py metadata block")
    text = text.replace(
        metadata_line,
        metadata_line
        + '                "request_seed_offset": self.request_seed_offset,\n',
        1,
    )

    path.write_text(text, encoding="utf-8")
    print("[sampling] patched runner.py")


def main() -> None:
    root = project_root()
    print(f"[sampling] project={root}")
    patch_runner(root / "src/stebench/runner.py")
    print("[sampling] apply complete")


if __name__ == "__main__":
    main()
