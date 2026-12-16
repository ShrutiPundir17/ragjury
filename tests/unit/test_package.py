import re

import ragjury
from ragjury.exceptions import (
    ConfigError,
    CorpusError,
    DatasetError,
    GateError,
    JudgeError,
    ProviderError,
    RAGJuryError,
    RetrievalError,
)


def test_version_is_pep440() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?", ragjury.__version__)


def test_all_errors_share_one_base() -> None:
    for error in (
        ConfigError,
        CorpusError,
        DatasetError,
        GateError,
        JudgeError,
        ProviderError,
        RetrievalError,
    ):
        assert issubclass(error, RAGJuryError)
