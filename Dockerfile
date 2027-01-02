# RAGJury: evaluation harness and dashboard, with CPU-only PyTorch.
#   docker compose up            # dashboard on http://localhost:8501, with Ollama
#   docker compose run --rm ragjury run --retrieval-only
# Everything you create (runs.db, caches, the corpus, labels) lives in /work, a volume.

FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_LOCKED=1 UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
# The environment is built where it will live: its scripts hard-code their Python's path.
WORKDIR /src
# Dependencies first, so code changes reuse this layer.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project --extra train
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-editable --extra train

FROM python:3.11-slim
LABEL org.opencontainers.image.title="RAGJury" \
      org.opencontainers.image.description="Evaluate RAG pipelines with a calibrated LLM judge and gate releases on quality." \
      org.opencontainers.image.source="https://github.com/ShrutiPundir17/ragjury" \
      org.opencontainers.image.licenses="MIT"
RUN useradd --create-home --uid 1000 ragjury
COPY --from=build /opt/venv /opt/venv
# The committed project files the commands read by default; copied into /work on start.
COPY configs /opt/ragjury/configs
COPY data/golden /opt/ragjury/data/golden
COPY data/labels /opt/ragjury/data/labels
COPY docs/calibration /opt/ragjury/docs/calibration
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN mkdir /work && chown ragjury:ragjury /work
ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/work/.cache/huggingface \
    OLLAMA_HOST=http://ollama:11434 \
    PYTHONUNBUFFERED=1
USER ragjury
WORKDIR /work
VOLUME /work
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)" || exit 1
ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["dashboard", "--host", "0.0.0.0"]
