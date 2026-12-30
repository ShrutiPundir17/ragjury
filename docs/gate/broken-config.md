## RAGJury quality gate: ❌ failed

Run `run-20261230-061832-f55b` (config `broken`) against baseline `run-20261221-073846-34fc` (config `baseline`) · full rule: 100 shared questions, drops tested at alpha 0.05.

| Metric | Run [95% CI] | Floor | Baseline → run (shared) | Change | p | Result |
|---|---|---|---|---|---|---|
| Recall@1 | 0.573 [0.484, 0.671] (n=85) | 0.75 | 0.847 → 0.573 (n=85) | -0.275 | <0.001 | ❌ fail |
| Faithfulness | 0.734 [0.654, 0.811] (n=100) | 0.8 | 0.988 → 0.821 (n=86) | -0.168 | <0.001 | ❌ fail |
| Correctness (pass rate) | 0.859 [0.776, 0.929] (n=85) | 0.65 | 0.929 → 0.859 (n=85) | -0.071 | 0.057 | ⚠️ warning |
| Refusal accuracy | 0.133 [0.000, 0.333] (n=15) | 0.7 | 0.867 → 0.133 (n=15) | -0.733 | <0.001 | ❌ fail |
| p95 latency | n/a | n/a | n/a | n/a | n/a | ⚪ skipped |

- **Recall@1:** 0.573 is below the floor 0.75
- **Faithfulness:** 0.734 is below the floor 0.8
- **Correctness (pass rate):** dropped 0.071 (allowed 0.07), p = 0.057: not significant at alpha 0.05
- **Refusal accuracy:** 0.133 is below the floor 0.7
- **p95 latency:** most answers in the run came from the LLM cache, so their latency is not real

Notes:

- Recall is at k = 1, the baseline's at k = 5.
