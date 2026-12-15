# Contributing

## Setup

```bash
make install   # installs dependencies with uv and the pre-commit hooks
make check     # must pass before every pull request
```

## Conventions

- **Layout:** code lives in `src/ragjury/`, one module per pipeline role; tests in `tests/unit/` mirror it.
- **Types:** every function is fully typed; `mypy --strict` must pass.
- **Data:** configs, JSONL files and LLM output are parsed into Pydantic models.
- **Pluggable parts:** each part implements a Protocol and is chosen by name in YAML.
- **No hidden state:** pass dependencies in; no global clients.
- **Metrics are pure:** lists in, numbers out, no I/O.
- **Errors:** raise a subclass of `RAGJuryError`; never score a failed judge call as 0.
- **Prompts:** judge prompts are versioned files in `src/ragjury/judge/prompts/`.
- **Style:** ruff formats and lints; Google-style docstrings; `logging`, never `print`.

## Tests

- Unit tests never call a real LLM; use the FakeLLM fixture.
- Integration tests are marked `@pytest.mark.integration` and need Ollama: `make test-integration`.
- Every bug fix comes with a regression test.

## Commits and pull requests

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `test:`,
`docs:`, `refactor:`, `chore:`, `ci:`. Keep each pull request to one change, and add an entry
under `Unreleased` in `CHANGELOG.md`.
