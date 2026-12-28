# RR-2 verification runs (added 20260725T045127Z UTC)

These transcripts support numbers cited in the main paper / technical supplement that were missing from the initial anonymous package (core Table 1/2 runs were already present).

| Group | Files | Expected n |
|---|---:|---|
| Same-source + ablations (a8a3bf lane) | *samesource*, *no-conv*, *no-repair*, *typed, *shuffled | 360/file |
| External set | ext-*.jsonl | 150 prim / 50 reject / 50 ledger |
| Restatement | *restatement* | 360 |
| Supplementary models | supp-gemma/hermes/falcon | 1080 prim / 360 guard |
| Hermes TypedLedger | supp-hermes3-8b-typed-ledger.jsonl | **21** (interrupted; paper N/A) |
| 27B scale | scale-qwen35-27b-* | 1080 prim / 360×2 |
| B4 provenance (post-hoc) | *b4hash*, *provenance* | 360×2 |

Hermes TypedLedger is the interrupted n=21 run matching the paper caption; a later complete host copy was not used in the manuscript and is omitted.

## Line counts
```
  150  ext-ministral3-14b-primitive.jsonl
   50  ext-ministral3-14b-reject-only.jsonl
   50  ext-ministral3-14b-typed-ledger.jsonl
  150  ext-olmo3-7b-primitive.jsonl
   50  ext-olmo3-7b-reject-only.jsonl
   50  ext-olmo3-7b-typed-ledger.jsonl
  150  ext-qwen35-9b-primitive.jsonl
   50  ext-qwen35-9b-reject-only.jsonl
   50  ext-qwen35-9b-typed-ledger.jsonl
  360  full-ministral3-14b-primitive-restatement.jsonl
  360  full-ministral3-14b-reject-only-samesource.jsonl
  360  full-ministral3-14b-typed-ledger-no-conv.jsonl
  360  full-ministral3-14b-typed-ledger-no-repair.jsonl
  360  full-ministral3-14b-typed-ledger-samesource.jsonl
  360  full-ministral3-14b-typed-ledger-shuffled.jsonl
  360  full-ministral3-14b-typed-ledger-typed.jsonl
  360  full-olmo3-7b-primitive-restatement.jsonl
  360  full-olmo3-7b-reject-only-samesource.jsonl
  360  full-olmo3-7b-typed-ledger-no-conv.jsonl
  360  full-olmo3-7b-typed-ledger-no-repair.jsonl
  360  full-olmo3-7b-typed-ledger-samesource.jsonl
  360  full-olmo3-7b-typed-ledger-shuffled.jsonl
  360  full-olmo3-7b-typed-ledger-typed.jsonl
  360  full-qwen35-9b-primitive-base-b4hash.jsonl
  360  full-qwen35-9b-primitive-provenance.jsonl
  360  full-qwen35-9b-primitive-restatement.jsonl
  360  full-qwen35-9b-reject-only-samesource.jsonl
  360  full-qwen35-9b-typed-ledger-no-conv.jsonl
  360  full-qwen35-9b-typed-ledger-no-repair.jsonl
  360  full-qwen35-9b-typed-ledger-samesource.jsonl
  360  full-qwen35-9b-typed-ledger-shuffled.jsonl
  360  full-qwen35-9b-typed-ledger-typed.jsonl
 1080  scale-qwen35-27b-primitive.jsonl
  360  scale-qwen35-27b-reject-only.jsonl
  360  scale-qwen35-27b-typed-ledger.jsonl
 1080  supp-falcon3-10b-primitive.jsonl
  360  supp-falcon3-10b-reject-only.jsonl
  360  supp-falcon3-10b-typed-ledger.jsonl
 1080  supp-gemma4-12b-primitive.jsonl
  360  supp-gemma4-12b-reject-only.jsonl
  360  supp-gemma4-12b-typed-ledger.jsonl
 1080  supp-hermes3-8b-primitive.jsonl
  360  supp-hermes3-8b-reject-only.jsonl
   21  supp-hermes3-8b-typed-ledger.jsonl
```
