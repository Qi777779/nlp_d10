# Baseline Test 600 — Top-K 10

## Run identity

- System: Classical RAG baseline A0
- Split: frozen Test 600
- Generator: Qwen3.8-Flash
- Judge: DeepSeek Flash
- Retrieval: BAAI/bge-base-en-v1.5, FAISS IndexFlatIP, Top-K 10
- Generation prompt: `baseline-cited-v3`
- Evaluation protocol: `d10-ragas-v1.5.3-final`
- Judge cache: disabled
- Generation run hash:
  `beb4190e74fce756810c58d0a5dcff28192ca21c4bd2531dca3e33aea0233246`
- Evaluation hash:
  `7e1ee78e0128c72ecd3ba01839683a082da4e80f9c3fb73c45c093d4c512c2dd`

## Integrity

- 600 generation rows and 600 evaluation rows
- 600 unique question IDs in the frozen Test order
- Completed generation and evaluation manifests
- No empty generation answers or system errors
- Ten retrieved passages for every question
- All generation calls finished with `stop`
- One Groundedness result is unresolved and remains in the saved evaluation

## Results

| Metric | Result |
|---|---:|
| Answer PASS | 349/600 (58.17%) |
| Strict Regression PASS | 133/600 (22.17%) |
| Strict Regression FAIL | 467/600 (77.83%) |
| Groundedness PASS | 167 |
| Citation Validity PASS | 334 |
| Citation Validity FAIL | 1 |
| Citation Correctness PASS | 140 |
| Citation Completeness PASS | 76 |
| Citation PASS | 76 |
| Gold Evidence Recall@10 mean | 56.98% |
| Generation latency p50 | 1308 ms |
| Generation latency p95 | 3236 ms |

The Test result follows the same pattern as the selected Dev Top-K 10 run:
Answer PASS was 57.78% on Dev and 58.17% on Test; strict Regression PASS was
21.67% on Dev and 22.17% on Test; mean Gold Evidence Recall@10 was 57.60% on
Dev and 56.98% on Test.

## Files

- `outputs/generator_comparison/qwen38flash/test.jsonl`
- `outputs/generator_comparison/qwen38flash/test.manifest.json`
- `outputs/generator_comparison/evaluation/qwen38flash_test.jsonl`
- `outputs/generator_comparison/evaluation/qwen38flash_test.manifest.json`
- `outputs/generator_comparison/evaluation/qwen38flash_test.summary.json`

These files are committed only on the `results/test600-topk10` branch. The
`main` branch continues to exclude local experiment outputs.
