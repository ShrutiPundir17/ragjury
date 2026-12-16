"""Download a pinned documentation corpus from GitHub, so every run tests the same documents.

A corpus source is a small YAML file under ``configs/corpus/`` that names a repository, the
exact commit to fetch, the docs folder, files to leave out, and the expected corpus hash.
`fetch_corpus` downloads that commit's archive, reads it in memory (nothing is extracted, so
archive paths can never escape the destination), inlines code includes, writes the Markdown
files, and checks the hash.

MkDocs sites such as FastAPI's keep code examples in separate files and pull them in with
``{* ../../docs_src/app.py hl[2] *}``, ``{!../../docs_src/page.html!}`` or ``{!> path!}``.
`inline_includes` replaces each directive with a fenced code block, honouring ``ln[a:b]``
line ranges, so chunks keep the code their text talks about.
"""

from __future__ import annotations

import io
import posixpath
import re
import shutil
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragjury.exceptions import CorpusError
from ragjury.pipeline.loaders import corpus_hash, load_corpus

_INCLUDE = re.compile(
    r"\{\*\s*(?P<path>\S+)(?P<options>[^*]*?)\s*\*\}|\{!>?\s*(?P<raw>[^!\s]+)\s*!\}"
)
_LINE_RANGE = re.compile(r"\bln\[(?P<ranges>[0-9:,\s]+)\]")
_FENCE_LANGUAGE = {".py": "python", ".html": "html", ".js": "javascript", ".json": "json"}


class CorpusSource(BaseModel):
    """Where a corpus comes from, pinned to one commit.

    Attributes:
        name: Folder name under the corpus root, e.g. ``fastapi``.
        repo: GitHub ``owner/name``.
        ref: Human-readable tag or branch the commit belongs to.
        commit: Full commit SHA that is actually fetched.
        docs_dir: Folder of Markdown files inside the repository.
        include_base: Folder that include paths are relative to (MkDocs' ``docs_dir``
            parent); ``None`` disables include inlining.
        exclude: Glob patterns, relative to ``docs_dir``, of files to leave out.
        license: Licence of the documents, recorded for attribution.
        corpus_hash: Expected `ragjury.pipeline.loaders.corpus_hash`; ``None`` skips the check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    ref: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    docs_dir: str
    include_base: str | None = None
    exclude: tuple[str, ...] = ()
    license: str = ""
    corpus_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @property
    def archive_url(self) -> str:
        """URL of the commit's source archive."""
        return f"https://codeload.github.com/{self.repo}/tar.gz/{self.commit}"


def load_source(path: Path) -> CorpusSource:
    """Read a corpus source YAML file.

    Raises:
        CorpusError: If the file is missing or invalid.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return CorpusSource.model_validate(data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        msg = f"invalid corpus source {path}: {exc}"
        raise CorpusError(msg) from exc


def _select_lines(text: str, options: str) -> str:
    match = _LINE_RANGE.search(options)
    if not match:
        return text
    lines = text.splitlines()
    picked: list[str] = []
    for part in match.group("ranges").split(","):
        bounds = part.strip()
        if not bounds:
            continue
        start_text, colon, end_text = bounds.partition(":")
        start = int(start_text) if start_text else 1
        last = int(end_text) if end_text else len(lines)
        end = last if colon else start
        picked.extend(lines[max(start, 1) - 1 : end])
    return "\n".join(picked)


def inline_includes(text: str, base: str, read: Callable[[str], str | None]) -> str:
    """Replace MkDocs include directives with fenced code blocks.

    Args:
        text: Markdown text.
        base: Repository folder include paths are relative to, e.g. ``docs/en``.
        read: Returns a repository file's text by its normalized path, or ``None``.

    Returns:
        The text with each resolvable include replaced; unresolvable ones are left as is.
    """

    def replace(match: re.Match[str]) -> str:
        relative = match.group("path") or match.group("raw")
        target = posixpath.normpath(posixpath.join(base, relative))
        if target.startswith(".."):
            return match.group(0)
        content = read(target)
        if content is None:
            return match.group(0)
        code = _select_lines(content, match.group("options") or "").rstrip("\n")
        language = _FENCE_LANGUAGE.get(posixpath.splitext(target)[1], "")
        return f"```{language}\n{code}\n```"

    return _INCLUDE.sub(replace, text)


@dataclass(frozen=True, slots=True)
class FetchResult:
    """What `fetch_corpus` wrote.

    Attributes:
        path: Folder holding the corpus.
        documents: Number of Markdown files written.
        corpus_hash: Hash of the written corpus.
    """

    path: Path
    documents: int
    corpus_hash: str


def _download(url: str) -> bytes:
    try:
        response = httpx.get(url, follow_redirects=True, timeout=120.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        msg = f"cannot download {url}: {exc}"
        raise CorpusError(msg) from exc
    return response.content


def _read_archive(data: bytes) -> dict[str, bytes]:
    """Return regular files in a .tar.gz by path, without the top-level folder."""
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                _, _, relative = member.name.partition("/")
                handle = archive.extractfile(member)
                if relative and handle is not None:
                    files[relative] = handle.read()
    except (tarfile.TarError, OSError) as exc:
        msg = f"cannot read the corpus archive: {exc}"
        raise CorpusError(msg) from exc
    return files


def fetch_corpus(
    source: CorpusSource,
    root: Path,
    *,
    download: Callable[[str], bytes] | None = None,
    verify: bool = True,
) -> FetchResult:
    """Download ``source`` into ``root / source.name``, replacing any earlier copy.

    Args:
        source: The pinned source.
        root: Corpus root, e.g. ``data/corpus``.
        download: Fetches a URL's bytes; defaults to an HTTPS download.
        verify: Check the result against ``source.corpus_hash`` when one is set.

    Returns:
        Where the corpus went, how many documents it has, and its hash.

    Raises:
        CorpusError: If the download fails, the docs folder is empty, or the hash differs.
    """
    files = _read_archive((download or _download)(source.archive_url))
    prefix = source.docs_dir.strip("/") + "/"

    def read_text(path: str) -> str | None:
        raw = files.get(path)
        return None if raw is None else raw.decode("utf-8", errors="replace")

    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{source.name}-", dir=root))
    try:
        written = 0
        for path, raw in sorted(files.items()):
            if not path.startswith(prefix) or not path.endswith(".md"):
                continue
            relative = posixpath.normpath(path.removeprefix(prefix))
            if relative.startswith(("..", "/")):
                continue  # a crafted archive path that would land outside the corpus
            if any(fnmatch(relative, pattern) for pattern in source.exclude):
                continue
            text = raw.decode("utf-8")
            if source.include_base is not None:
                text = inline_includes(text, source.include_base.strip("/"), read_text)
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            written += 1
        if written == 0:
            msg = f"no Markdown files under {source.docs_dir} at {source.commit}"
            raise CorpusError(msg)
        digest = corpus_hash(load_corpus(staging))
        if verify and source.corpus_hash is not None and digest != source.corpus_hash:
            msg = (
                f"corpus hash mismatch for {source.name}: expected {source.corpus_hash}, "
                f"got {digest}"
            )
            raise CorpusError(msg)
        destination = root / source.name
        if destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return FetchResult(destination, written, digest)
