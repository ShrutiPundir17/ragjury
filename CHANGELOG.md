# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Correct citations were flagged as made-up when the model copied the folder from `grounded_v1`'s example id (e.g. `[docs/tutorial/body.md#chunk_0]`). New default prompt `grounded_v2` shows no example id, asks for ids copied exactly from each passage's first line, and requires at least one citation unless refusing; `grounded_v1` is unchanged. Citations that add or drop whole leading folders of exactly one context id are now credited to it. The default config hash changes with the new prompt.

### Added

- Project skeleton: `src/` package layout, CLI entry point, tooling (uv, ruff, mypy, pytest, pre-commit).
- CI workflow: lint, strict type-check and unit tests with coverage on every push and pull request.
- Pull request checks modelled on Haystack, Phoenix, Pydantic and uv: lint, type-check and tests on Python 3.11-3.13 as separate jobs; a package build that installs the wheel in a clean environment and smoke-tests it; dependency review (vulnerabilities, GPL/AGPL licences); zizmor audit of the workflows; Conventional Commits PR titles. One `CI passed` job gathers the CI results for branch protection.
- Repository security: Dependabot vulnerability alerts and security fixes on, a 7-day Dependabot cooldown for routine updates, and a CODEOWNERS file.
- `PipelineConfig` (Pydantic, frozen) with `config_hash()`, the SHA-256 of its sorted JSON, plus `load_config()` and `configs/pipelines/baseline.yaml`.
- Markdown loader (`pipeline/loaders.py`): strips YAML front matter into metadata, splits each document into sections with heading paths and character offsets, and computes a corpus hash.
- Chunkers (`pipeline/chunkers.py`): fixed-token, recursive and heading-aware, behind one `Chunker` interface and chosen by `PipelineConfig.chunker`. Chunks are exact slices with stable `doc_id#chunk_n` ids; token counting is pluggable.
- Embedders (`pipeline/embedders.py`): sentence-transformers wrapper with batch encoding, model-specific query/document prefixes, and an on-disk SQLite embedding cache keyed by (model, text hash).
- Dependencies: `sentence-transformers`, `numpy`, `torch` (CPU-only build on Linux, so CI skips the CUDA libraries).
- Retrievers (`pipeline/retrievers.py`): Chroma dense (cosine, persistent index reused when unchanged), BM25 (Lucene IDF), and hybrid with reciprocal rank fusion, behind one `Retriever` interface and chosen by `PipelineConfig.retriever`.
- LLM providers (`providers/`): one `LLMClient.complete(prompt, model)` for Ollama, Groq, Gemini and any OpenAI-compatible server, with a SQLite cache for temperature-0 calls, per-provider token-bucket rate limits, and retries with exponential backoff that honour `Retry-After`.
- Grounded generator (`pipeline/generators.py`) with the versioned `grounded_v1` prompt: answers only from retrieved chunks, cites chunk ids, and replies "I don't know based on the provided documents." when they are not enough. Citations are parsed into valid and made-up ids, and refusals are detected.
- Ollama requests an 8,192-token context window (`OLLAMA_NUM_CTX`), since Ollama's default silently truncates long RAG prompts.
- Pipeline interface (`pipeline/base.py`): `answer(question) -> Answer` with contexts, citations, refusal flag, token usage and retrieval/generation latency; `build_pipeline()` assembles and indexes it from a config.
- `ragjury ask` command: answers a question with sources, made-up citation warnings, timing and tokens. Reads keys from `.env`.
- Pinned corpus (`configs/corpus/fastapi.yaml`, FastAPI 0.168.1) and `ragjury corpus fetch` / `make corpus`: downloads the release archive, inlines MkDocs code includes, skips changelog and reference stubs, and checks the corpus hash.
