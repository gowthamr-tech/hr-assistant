# syntax=docker/dockerfile:1
#
# Image for a free Hugging Face Docker Space. Same runtime as the main Dockerfile, plus the
# ./data folder (corpus, manifest, veltrix.db) baked in, since a Space has no volume mount.
# scripts/deploy_hf.py assembles the build context; do not build this from the repo root.
#
# Spaces run the container as uid 1000, so data is owned by that user and SQLite can write.
# Space storage is ephemeral: leave requests, tickets and chats reset when the Space restarts.

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TIKTOKEN_CACHE_DIR=/opt/cache/tiktoken \
    EMBEDDING_CACHE_DIR=/opt/cache/fastembed \
    HF_HUB_OFFLINE=1 \
    HOME=/tmp \
    LOG_FORMAT=json

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

RUN mkdir -p "$TIKTOKEN_CACHE_DIR" "$EMBEDDING_CACHE_DIR" \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && HF_HUB_OFFLINE=0 python -c "import os; from fastembed import TextEmbedding; \
TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir=os.environ['EMBEDDING_CACHE_DIR'])" \
    && chmod -R a+rX /opt/cache

COPY --chown=1000:1000 app ./app
COPY --chown=1000:1000 data ./data
USER 1000

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--no-access-log", "--no-server-header", "--timeout-graceful-shutdown", "30"]
