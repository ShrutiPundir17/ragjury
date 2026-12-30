## RAGJury quality gate: ✅ passed

Run `run-20261230-070612-0268` (config `baseline`) against baseline `run-20261230-070539-f167` (config `baseline`) · full rule: 100 shared questions, drops tested at alpha 0.05.

| Metric | Run [95% CI] | Floor | Baseline → run (shared) | Change | p | Result |
|---|---|---|---|---|---|---|
| Recall@5 | 0.847 [0.776, 0.914] (n=85) | 0.75 | 0.847 → 0.847 (n=85) | +0.000 | 1.000 | ✅ pass |
| Faithfulness | 0.988 [0.971, 1.000] (n=86) | 0.8 | 0.988 → 0.988 (n=86) | +0.000 | 1.000 | ✅ pass |
| Correctness (pass rate) | 0.941 [0.882, 0.988] (n=85) | 0.65 | 0.941 → 0.941 (n=85) | +0.000 | 1.000 | ✅ pass |
| Refusal accuracy | 0.867 [0.667, 1.000] (n=15) | 0.7 | 0.867 → 0.867 (n=15) | +0.000 | 1.000 | ✅ pass |
| p95 latency | n/a | n/a | n/a | n/a | n/a | ⚪ skipped |

- **Recall@5:** above the floor; no drop beyond the allowed 0.05
- **Faithfulness:** above the floor; no drop beyond the allowed 0.05
- **Correctness (pass rate):** above the floor; no drop beyond the allowed 0.07
- **Refusal accuracy:** above the floor; no drop beyond the allowed 0.1
- **p95 latency:** most answers in the run came from the LLM cache, so their latency is not real

Notes:

- Same pipeline config as the baseline.
