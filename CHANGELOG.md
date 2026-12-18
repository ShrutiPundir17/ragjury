# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- The Review page showed questions and reference answers as Markdown, so stored text could display differently from what is saved: `"__main__"` appeared as a bold "main", and `$…$`, `*`, `[…]` or `:emoji:` codes could change too. Both are now shown exactly as written, with backtick code spans still formatted as code.

- `ragjury golden generate` stopped on the first draft that failed at the LLM, e.g. when Ollama aborted a reply with "token repeat limit reached" (a model loop that repeats at temperature 0). Such a draft is now recorded as a `provider_error` rejection and the run goes on; three failures in a row still stop it, since that means the LLM is down.
- Generation prompts `<type>_v2` (now the default) add a rule on escaping double quotes inside JSON strings: with v1, a draft quoting code such as `host="0.0.0.0"` made `qwen2.5:7b-instruct` loop in JSON mode until Ollama aborted it. On nine quote-heavy chunks, valid replies went from 8/9 to 9/9. Replies are capped at 600 tokens (`max_tokens`), and Ollama's "token repeat limit reached" error is no longer retried, since at temperature 0 a retry repeats the loop exactly. The v1 prompts are unchanged.
- Chunks were too long for the embedding model: sizes were counted in words, but bge-small reads at most 512 of its own tokens and silently ignores the rest, so 75% of baseline chunks lost their end. `build_pipeline` now counts tokens with the embedder's own tokenizer (`ModelTokenizer`) and caps `chunk_size` at the model's window (510 for bge-small: 512 minus `[CLS]` and `[SEP]`), saying so when it does. Chunk ids and counts change (baseline: 624 to 749 chunks).
- The test for archive paths escaping the corpus folder looked in the wrong place and would have passed without the protection; it now covers three escape paths and fails when the check is removed.
- `BM25Retriever.retrieve` relied on an `assert`, which `python -O` removes; it is now an explicit check that raises `RetrievalError`.
- Correct citations were flagged as made-up when the model copied the folder from `grounded_v1`'s example id (e.g. `[docs/tutorial/body.md#chunk_0]`). New default prompt `grounded_v2` shows no example id, asks for ids copied exactly from each passage's first line, and requires at least one citation unless refusing; `grounded_v1` is unchanged. Citations that add or drop whole leading folders of exactly one context id are now credited to it. The default config hash changes with the new prompt.

### Added
- The frozen golden set, `data/golden/golden_set.jsonl`: 100 questions that pass `ragjury golden validate` with the planned counts. 85 were accepted from the 250 candidates (most with edited wording or answers; 7 more rejected with reasons), and 15 were written by hand (`handwritten.jsonl`: 10 unanswerable topics absent from the docs, 5 false-premise questions whose correction is in the docs). Decisions are in `review_decisions.jsonl`; SHA-256 hashes of the golden set and smoke subset are in `SHA256SUMS`.
- `ragjury golden smoke` writes `golden_smoke.jsonl`: a seeded subset (default 25 questions, seed 42) stratified by question type with largest-remainder quotas and at least one question per type.
- `ragjury golden validate`: schema and review checks, gold spans against the corpus, exact and near-duplicate questions (embedding similarity above 0.92), and type counts against the plan; `--partial` skips the counts while reviewing.
- Dashboard **Review** page and `ragjury dashboard`: accept, edit or reject each golden-set candidate. Decisions go to an append-only log (`review_decisions.jsonl`) and `golden_set.jsonl` is rebuilt after every decision, with stable `qNNN` ids and the reviewer's name. The dashboard listens on localhost only, since the page writes files.
- Draft golden-set data: 250 candidate questions (factual 88, multi-hop 59, comparison 35, procedural 44, numeric 24) generated with `qwen2.5:7b-instruct`, and the 200 rejected drafts with their reasons, in `data/golden/`.

- Golden-set question generator (`datagen/generate.py`, `ragjury golden generate`): drafts about 250 candidates in the plan's proportions (factual 88, multi-hop 59, comparison 35, procedural 44, numeric 24) with one versioned prompt per type. Source chunks come from the reference chunker (fixed, 512 tokens capped at the embedder's window, 64 overlap), rotate across documents in a seeded order, and pair related chunks from other documents (multi-hop, 2-3 chunks) or other sections (comparison) by embedding similarity. Every evidence quote must be found in the documents, tolerating whitespace and Markdown marks; its exact position becomes a gold span. Drafts are rejected with a reason when the reply is invalid, the quote is missing, the question refers to "the passage", a multi-passage question quotes only one passage, a numeric answer has no number, or the question duplicates an earlier one; reviewers see flags for copied wording and dropped quotes.
- Golden-set schema (`datagen/schema.py`): `GoldenQuestion` with gold doc ids, reference chunk ids and exact text spans, seven question types, and JSONL read/write with line-numbered errors.
- Community files: a Contributor Covenant 2.1 code of conduct, bug and feature issue forms, and a note in `SECURITY.md` on dependency advisories that do not affect RAGJury.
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
