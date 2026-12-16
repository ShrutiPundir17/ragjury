# RAGJury

[![CI](https://github.com/ShrutiPundir17/ragjury/actions/workflows/ci.yml/badge.svg)](https://github.com/ShrutiPundir17/ragjury/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

**Know whether a change to your RAG system made it better or worse, and block the merge if it got worse.**

RAGJury evaluates any RAG pipeline against a human-reviewed golden set. It scores retrieval
(hit rate, recall@k, MRR, nDCG) and answers (faithfulness, relevance, correctness, refusals)
with an LLM judge that is checked against human labels first. Every run is stored with its
config, cost and latency, and a CI gate fails a pull request only when quality drops by a
statistically real amount.

> **Status:** early development. Phase 1 of 9 is done: the baseline RAG pipeline answers
> questions with citations. Evaluation arrives in the next phases.

## Principles

- **Runs for $0.** Local models through [Ollama](https://ollama.com) by default; no paid API is ever required.
- **Pluggable.** Any pipeline that implements `answer(question) -> {answer, contexts, usage}` can be evaluated.
- **Trust, then verify.** The judge's agreement with humans (Cohen's kappa) is measured and reported.
- **Noise-aware.** Bootstrap confidence intervals and paired tests separate real regressions from noise.

## Try the baseline pipeline

Requires [uv](https://docs.astral.sh/uv/), Python 3.11 and [Ollama](https://ollama.com).

```bash
make install                        # dependencies + git hooks
ollama pull qwen2.5:7b-instruct     # the local answer model (4.7 GB)
make corpus                         # FastAPI docs at release 0.168.1, hash-checked
uv run ragjury ask "How do I add CORS?"
```

The answer cites the chunks it used, for example `[tutorial/cors.md#chunk_2]`, and says
"I don't know based on the provided documents." when the docs don't cover the question.
The first run embeds the corpus (about a minute on a laptop); later runs reuse the caches in
`.cache/ragjury/`. Settings live in [configs/pipelines/baseline.yaml](configs/pipelines/baseline.yaml).

## Development

```bash
make install   # dependencies + git hooks
make check     # lint, type-check and unit tests (the same steps as CI)
make help      # every command
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions.

## License

[MIT](LICENSE)
