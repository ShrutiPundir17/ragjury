"""Tests for ragjury.corpus. Archives are built in memory; nothing is downloaded."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

import ragjury.corpus as corpus_module
from ragjury import cli
from ragjury.corpus import CorpusSource, fetch_corpus, inline_includes, load_source
from ragjury.exceptions import CorpusError

COMMIT = "a" * 40
FILES = {
    "docs/en/docs/index.md": "# Home\n\nWelcome.\n",
    "docs/en/docs/tutorial/cors.md": "# CORS\n\n{* ../../docs_src/cors/app.py hl[2] *}\n",
    "docs/en/docs/release-notes.md": "# Release notes\n",
    "docs/en/docs/img/logo.png": "binary",
    "docs/es/docs/index.md": "# Inicio\n",
    "docs_src/cors/app.py": "from fastapi import FastAPI\napp = FastAPI()\n",
}


def archive(files: dict[str, str], top: str = "repo-abc") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, text in files.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(f"{top}/{path}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def source(**overrides: object) -> CorpusSource:
    values: dict[str, object] = {
        "name": "demo",
        "repo": "owner/repo",
        "ref": "1.0",
        "commit": COMMIT,
        "docs_dir": "docs/en/docs",
        "include_base": "docs/en",
        "exclude": ["release-notes.md"],
    }
    values.update(overrides)
    return CorpusSource.model_validate(values)


SOURCES = {"docs_src/a.py": "line1\nline2\nline3\nline4\n", "docs_src/t.html": "<p>{{ x }}</p>\n"}


class TestInlineIncludes:
    def read(self, path: str) -> str | None:
        return SOURCES.get(path)

    def test_code_include_becomes_a_fenced_block(self) -> None:
        text = "Before\n{* ../../docs_src/a.py hl[2] *}\nAfter"
        assert inline_includes(text, "docs/en", self.read) == (
            "Before\n```python\nline1\nline2\nline3\nline4\n```\nAfter"
        )

    @pytest.mark.parametrize(
        ("options", "expected"),
        [("ln[2:3]", "line2\nline3"), ("ln[3:]", "line3\nline4"), ("ln[1,4]", "line1\nline4")],
    )
    def test_line_ranges(self, options: str, expected: str) -> None:
        text = f"{{* ../../docs_src/a.py {options} hl[1] *}}"
        assert inline_includes(text, "docs/en", self.read) == f"```python\n{expected}\n```"

    @pytest.mark.parametrize(
        "directive", ["{!../../docs_src/t.html!}", "{!> ../../docs_src/t.html!}"]
    )
    def test_snippet_includes(self, directive: str) -> None:
        assert inline_includes(directive, "docs/en", self.read) == "```html\n<p>{{ x }}</p>\n```"

    def test_unresolvable_includes_are_left_alone(self) -> None:
        text = "{* ../../docs_src/missing.py *} {* ../../../../etc/passwd *}"
        assert inline_includes(text, "docs/en", self.read) == text


class TestFetchCorpus:
    def test_writes_docs_with_includes_and_exclusions(self, tmp_path: Path) -> None:
        urls: list[str] = []

        def download(url: str) -> bytes:
            urls.append(url)
            return archive(FILES)

        result = fetch_corpus(source(), tmp_path, download=download)
        assert urls == [f"https://codeload.github.com/owner/repo/tar.gz/{COMMIT}"]
        assert result.path == tmp_path / "demo"
        assert result.documents == 2
        written = sorted(p.relative_to(result.path).as_posix() for p in result.path.rglob("*"))
        assert written == ["index.md", "tutorial", "tutorial/cors.md"]
        cors = (result.path / "tutorial" / "cors.md").read_text()
        assert "```python\nfrom fastapi import FastAPI\napp = FastAPI()\n```" in cors
        assert [p.name for p in tmp_path.iterdir()] == ["demo"]  # no staging folder left

    def test_hash_is_stable_and_checked(self, tmp_path: Path) -> None:
        first = fetch_corpus(source(), tmp_path, download=lambda url: archive(FILES))
        pinned = source(corpus_hash=first.corpus_hash)
        again = fetch_corpus(pinned, tmp_path, download=lambda url: archive(FILES))
        assert again.corpus_hash == first.corpus_hash

        changed = {**FILES, "docs/en/docs/index.md": "# Home\n\nChanged.\n"}
        with pytest.raises(CorpusError, match="hash mismatch"):
            fetch_corpus(pinned, tmp_path, download=lambda url: archive(changed))
        assert (tmp_path / "demo" / "index.md").read_text() == "# Home\n\nWelcome.\n"
        fetch_corpus(pinned, tmp_path, download=lambda url: archive(changed), verify=False)
        assert "Changed" in (tmp_path / "demo" / "index.md").read_text()

    def test_replaces_an_earlier_copy(self, tmp_path: Path) -> None:
        stale = tmp_path / "demo" / "old.md"
        stale.parent.mkdir(parents=True)
        stale.write_text("# Old\n")
        fetch_corpus(source(), tmp_path, download=lambda url: archive(FILES))
        assert not stale.exists()

    def test_glob_exclusions(self, tmp_path: Path) -> None:
        result = fetch_corpus(
            source(exclude=["tutorial/*", "release-notes.md"]),
            tmp_path,
            download=lambda url: archive(FILES),
        )
        assert result.documents == 1

    def test_no_docs(self, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match="no Markdown files"):
            fetch_corpus(source(docs_dir="nothing"), tmp_path, download=lambda url: archive(FILES))

    def test_bad_archive(self, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match="cannot read the corpus archive"):
            fetch_corpus(source(), tmp_path, download=lambda url: b"not a tarball")

    @pytest.mark.parametrize(
        "member",
        [
            "docs/en/docs/../../../../escape.md",
            "docs/en/docs/../../../../../../escape.md",
            "docs/en/docs/tutorial/../../../../../escape.md",
        ],
    )
    def test_archive_paths_cannot_escape(
        self, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, member: str
    ) -> None:
        # Nest the root deep enough that every ".." above still lands inside tmp_path,
        # so an escaped file would be found by the search below.
        root = tmp_path / "a" / "b" / "c" / "d" / "e" / "f" / "root"
        evil = {**FILES, member: "# Evil\n"}
        result = fetch_corpus(source(), root, download=lambda url: archive(evil))
        clean = fetch_corpus(
            source(), tmp_path_factory.mktemp("clean"), download=lambda url: archive(FILES)
        )
        assert result.documents == clean.documents
        assert list(tmp_path.rglob("escape.md")) == []
        assert all(p.resolve().is_relative_to(root) for p in tmp_path.rglob("*.md"))


class TestSource:
    def test_pinned_fastapi_source_is_valid(self) -> None:
        pinned = load_source(Path(__file__).parents[2] / "configs" / "corpus" / "fastapi.yaml")
        assert pinned.name == "fastapi"
        assert pinned.corpus_hash is not None

    @pytest.mark.parametrize(
        "change", [{"commit": "main"}, {"repo": "no-slash"}, {"name": "../x"}, {"extra": 1}]
    )
    def test_rejects_unpinned_or_unsafe_values(self, change: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            source(**change)

    def test_invalid_file(self, tmp_path: Path) -> None:
        path = tmp_path / "s.yaml"
        path.write_text("name: x\n")
        with pytest.raises(CorpusError, match="invalid corpus source"):
            load_source(path)


class TestDownloadAndCommand:
    def test_download_errors_become_corpus_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(url: str, **kwargs: object) -> httpx.Response:
            raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx, "get", refuse)
        with pytest.raises(CorpusError, match="cannot download"):
            fetch_corpus(source(), tmp_path)

    def test_fetch_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(corpus_module, "_download", lambda url: archive(FILES), raising=True)
        spec = tmp_path / "demo.yaml"
        spec.write_text(
            "name: demo\nrepo: owner/repo\nref: '1.0'\n"
            f"commit: {COMMIT}\ndocs_dir: docs/en/docs\ninclude_base: docs/en\n"
        )
        result = CliRunner().invoke(
            cli.app, ["corpus", "fetch", str(spec), "--root", str(tmp_path)]
        )
        assert result.exit_code == 0, result.output
        assert "Wrote 3 documents" in result.output
        assert "corpus_hash: " in result.output

    def test_fetch_command_reports_errors(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(cli.app, ["corpus", "fetch", str(tmp_path / "missing.yaml")])
        assert result.exit_code == 1
        assert "invalid corpus source" in result.output
