# STEBench & TypedLedger (AAMAS 2027)

Official artifact repository and extended technical supplement for the **AAMAS 2027 Proceedings (Research Paper Track)** paper:

> **Same Primitive, Wrong Meaning: Semantic Type Erasure and Dispatch-Time Recovery in Multi-Step LLM Agents**  
> Yibin Chen, Xiaofei Di, Haiming Liu  
> Beijing Jiaotong University  
> *Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)*, 3–7 May 2027, Hanoi, Vietnam.

## Quick Links

- **Extended Technical Supplement (Proofs, Preregistration, Full Per-Lane Tables, Camera-Ready Rebuttal Evaluations):** [`docs/supplementary.pdf`](docs/supplementary.pdf)
- **Artifact Guide & Transcript Coverage:** [`ARTIFACT-GUIDE.md`](ARTIFACT-GUIDE.md)
- **Offline Reproduction Instructions:** [`REPRODUCE.md`](REPRODUCE.md)

## Repository Layout

- `src/stebench/` — Benchmark generator, executable environment, TypedLedger dispatch-time guard, and evaluation harness.
- `tests/` — Unit and contract tests for generator, environment, dataset splits, and external chains.
- `configs/` — Pinned benchmark, external chain, chat-template, and model registry configurations.
- `artifacts/` — Frozen datasets (`pilot`, `full`, `external`), paired outcomes (`artifacts/analysis/paired_outcomes.csv`), per-lane aggregates (`artifacts/analysis/lane_aggregates.csv`), mixed-effects tables, and shipped run logs.
- `analysis/` — Dependency-free scripts to recompute main-paper Table 2 (`recompute_main_table.py`), confirmatory paired tests (`recompute_confirmatory.py`, `paired_tests.py`), and lane aggregates (`lane_aggregates.py`).
- `rebuttal_aamas2027/` — Verified JSON summaries for the camera-ready evaluations: frozen-build interface vs. runtime typing (`Typed / Erased+L / Typed+L`), length-matched `Erased+Filler`, explicit `ask_clarification`, natural-name `Tracked-Mismatch-Only` (TMO) gating, fixed-config commercial API lanes (DeepSeek-V4.1-Flash, GLM-5.3-Flash, Claude Haiku 5.5), and 50-chain recovered-declaration controls (`reject-only(inferred)` and `confidence_fail_closed`).
- `docs/supplementary.pdf` — Complete extended technical supplement (CC BY 4.0).

## Offline Verification (No GPU or API Required)

```bash
# 1. Recompute main-table open-weight rows offline from shipped artifacts
python3 analysis/recompute_main_table.py

# 2. Recompute preregistered confirmatory paired tests
python3 analysis/recompute_confirmatory.py

# 3. Run paired tests from paired_outcomes.csv
python3 analysis/paired_tests.py --source csv
```

## Citation

```bibtex
@inproceedings{chen2027stebench,
  title     = {Same Primitive, Wrong Meaning: Semantic Type Erasure and Dispatch-Time Recovery in Multi-Step {LLM} Agents},
  author    = {Chen, Yibin and Di, Xiaofei and Liu, Haiming},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  editor    = {Baldoni, Matteo and Fang, Fei and Yeoh, William and Yorke-Smith, Neil},
  year      = {2027},
  address   = {Hanoi, Vietnam},
  publisher = {IFAAMAS}
}
```

*(The assigned IFAAMAS DOI `10.65109/...` will be added here once published in the AAMAS 2027 proceedings.)*

## License

Code is released under the MIT License (`LICENSE`); the extended technical supplement (`docs/supplementary.pdf`) and documentation are licensed under CC BY 4.0.
