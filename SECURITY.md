# Security policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub security advisories](../../security/advisories/new), not in a public issue.

## How RAGJury handles secrets and uploads

- API keys are read from environment variables or `.env`, which is git-ignored. They are never logged or stored.
- In the hosted "Try it" page, a visitor's key lives only in the browser session and is never written to disk.
- Uploaded files are parsed as text only and never executed.
- HTTP endpoint mode calls HTTPS only and blocks private and local IP ranges.
