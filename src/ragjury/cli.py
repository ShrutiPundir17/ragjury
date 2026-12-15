"""Command-line interface: the `ragjury` command."""

from typing import Annotated

import typer

from ragjury import __version__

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
