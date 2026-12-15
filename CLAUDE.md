# RAGJury: notes for AI coding assistants

RAGJury is a zero-cost RAG evaluation harness: golden set, retrieval metrics, a calibrated
LLM judge, a SQLite run store, a Streamlit dashboard and a CI quality gate.

## Commands

- `make check`: lint + strict type-check + unit tests. Run it before saying work is done.
- `make format`: auto-format and auto-fix.
- `uv add <pkg>` / `uv add --dev <pkg>`: add dependencies. Never edit `uv.lock` by hand.

## Rules

- Python 3.11, `src/` layout, everything fully typed (`mypy --strict`).
- Unit tests must not call real LLMs or the network; use fakes. Mark Ollama tests `integration`.
- Metric functions stay pure. A judge failure raises `JudgeError`; it is never scored as 0.
- No paid API may become required. Ollama is the default provider.
- Never commit `.env`, keys, `data/corpus/` or `*.db` files.
- Conventional Commits; update `CHANGELOG.md` under `Unreleased`.
