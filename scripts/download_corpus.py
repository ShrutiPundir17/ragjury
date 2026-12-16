"""Download a pinned corpus. Same as `ragjury corpus fetch` or `make corpus`.

Usage: uv run python scripts/download_corpus.py [configs/corpus/fastapi.yaml]
"""

import sys
from pathlib import Path

from ragjury.corpus import fetch_corpus, load_source


def main() -> None:
    source = load_source(Path(sys.argv[1] if len(sys.argv) > 1 else "configs/corpus/fastapi.yaml"))
    result = fetch_corpus(source, Path("data/corpus"))
    print(f"Wrote {result.documents} documents to {result.path} (hash {result.corpus_hash})")


if __name__ == "__main__":
    main()
