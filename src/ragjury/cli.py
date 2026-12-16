"""Command-line interface: the `ragjury` command."""

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from ragjury import __version__
from ragjury.config import load_config
from ragjury.corpus import fetch_corpus, load_source
from ragjury.env import load_dotenv
from ragjury.exceptions import CorpusError, RAGJuryError
from ragjury.pipeline.base import DEFAULT_CACHE_DIR, build_pipeline
from ragjury.providers import LLMCache, LLMClient

app = typer.Typer(
    name="ragjury",
    help="Evaluate any RAG pipeline and gate releases on its quality.",
    no_args_is_help=True,
    add_completion=False,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"ragjury {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Evaluate any RAG pipeline and gate releases on its quality."""


def _fail(error: Exception) -> NoReturn:
    typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _progress(message: str) -> None:
    typer.secho(message, fg=typer.colors.BRIGHT_BLACK, err=True)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Pipeline config YAML.")
    ] = Path("configs/pipelines/baseline.yaml"),
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = Path(
        "data/corpus/fastapi"
    ),
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Embedding cache and vector index folder.")
    ] = DEFAULT_CACHE_DIR,
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Print the retrieved chunk texts too.")
    ] = False,
) -> None:
    """Answer a question with the RAG pipeline and show its sources."""
    load_dotenv()
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    try:
        config = load_config(config_path)
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            pipeline = build_pipeline(
                config, corpus, client, cache_dir=cache_dir, progress=_progress
            )
            _progress(f"Asking {config.generator_model}")
            answer = pipeline.answer(question)
    except (RAGJuryError, ValueError) as error:
        _fail(error)

    typer.echo(f"\n{answer.text}\n")
    typer.secho("Sources", bold=True)
    for hit in answer.contexts:
        cited = hit.chunk.chunk_id in answer.citations
        marker = typer.style("cited", fg=typer.colors.GREEN) if cited else "     "
        heading = " > ".join(hit.chunk.heading_path)
        typer.echo(f"  {hit.rank}. {marker} {hit.chunk.chunk_id}  {heading}  ({hit.score:.3f})")
        if show_context:
            typer.secho("     " + hit.chunk.text.strip().replace("\n", "\n     "), dim=True)
    for chunk_id in answer.invalid_citations:
        typer.secho(f"  !  made-up citation: {chunk_id}", fg=typer.colors.YELLOW)
    usage = answer.usage
    typer.secho(
        f"\nRetrieval {answer.retrieval_ms:,.0f} ms · generation {answer.generation_ms:,.0f} ms"
        f" · {usage.prompt_tokens:,} + {usage.completion_tokens:,} tokens"
        f"{' (cached)' if usage.cached else ''} · {config.generator_model}",
        dim=True,
    )


corpus_app = typer.Typer(help="Download and inspect document corpora.", no_args_is_help=True)
app.add_typer(corpus_app, name="corpus")


@corpus_app.command("fetch")
def corpus_fetch(
    source_path: Annotated[Path, typer.Argument(help="Corpus source YAML.")] = Path(
        "configs/corpus/fastapi.yaml"
    ),
    root: Annotated[Path, typer.Option("--root", help="Corpus root folder.")] = Path("data/corpus"),
    verify: Annotated[
        bool, typer.Option("--verify/--no-verify", help="Check the pinned corpus hash.")
    ] = True,
) -> None:
    """Download a pinned corpus and check its hash."""
    try:
        source = load_source(source_path)
        _progress(f"Downloading {source.repo} at {source.ref} ({source.commit[:12]})")
        result = fetch_corpus(source, root, verify=verify)
    except RAGJuryError as error:
        _fail(error)
    typer.echo(f"Wrote {result.documents} documents to {result.path}")
    typer.echo(f"corpus_hash: {result.corpus_hash}")
