# RAGJury

**Know whether a change to your RAG system made it better or worse, and block the merge if it got worse.**

RAGJury evaluates any RAG pipeline against a human-reviewed golden set. It scores retrieval
(hit rate, recall@k, MRR, nDCG) and answers (faithfulness, relevance, correctness, refusals)
with an LLM judge that is checked against human labels first. Every run is stored with its
config, cost and latency, and a CI gate fails a pull request only when quality drops by a
statistically real amount.

> **Status:** early development (phase 0 of 9). Nothing here is ready to use yet.

## Principles

- **Runs for $0.** Local models through [Ollama](https://ollama.com) by default; no paid API is ever required.
- **Pluggable.** Any pipeline that implements `answer(question) -> {answer, contexts, usage}` can be evaluated.
- **Trust, then verify.** The judge's agreement with humans (Cohen's kappa) is measured and reported.
- **Noise-aware.** Bootstrap confidence intervals and paired tests separate real regressions from noise.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
make install   # dependencies + git hooks
make check     # lint, type-check and unit tests (the same steps as CI)
make help      # every command
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions.

## License

[MIT](LICENSE)
