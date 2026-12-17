# Security policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub security advisories](../../security/advisories/new), not in a public issue.

## How RAGJury handles secrets and uploads

- API keys are read from environment variables or `.env`, which is git-ignored. They are never logged or stored.
- In the hosted "Try it" page, a visitor's key lives only in the browser session and is never written to disk.
- Uploaded files are parsed as text only and never executed.
- HTTP endpoint mode calls HTTPS only and blocks private and local IP ranges.

## Dependency advisories that do not affect RAGJury

These advisories are open against dependencies, but RAGJury never runs the affected code.
They are reviewed again whenever the dependency is updated.

| Package | Advisories | Why RAGJury is not affected |
|---|---|---|
| `chromadb` 1.5.9 | GHSA-f4j7-r4q5-qw2c, GHSA-36p7-vc44-83pf, GHSA-xph7-9rjv-w5fr, GHSA-2wm9-hf6c-p5cr | All four are in the Chroma **server**: its HTTP API, authentication and server-side embedding functions. RAGJury runs Chroma embedded in its own process (`chromadb.PersistentClient` or `EphemeralClient`), never starts the server, and passes `embedding_function=None`, embedding the text itself. |
| `orjson` 3.13.0 | Memory-safety issues with crafted JSON input | Installed only as a `chromadb` dependency. `chromadb` imports it when it loads, but calls it only in its HTTP client and server, to parse JSON sent over the network; RAGJury makes no network calls to Chroma. |
