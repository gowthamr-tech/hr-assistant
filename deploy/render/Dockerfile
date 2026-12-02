# syntax=docker/dockerfile:1
#
# Image for a free Render web service. Same runtime as the main Dockerfile, plus the
# ./data folder (corpus, manifest, veltrix.db) baked in, since a free service has no persistent disk.
# scripts/deploy_render.py assembles the build context; do not build this from the repo root.
#
# Runs as uid 1000 so SQLite can write to the baked-in data.
# Render free disks are ephemeral: leave requests, tickets and chats reset on every restart or deploy.

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TIKTOKEN_CACHE_DIR=/opt/cache/tiktoken \
    HF_HOME=/opt/cache/huggingface \
    HOME=/tmp \
    LOG_FORMAT=json

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Embedding and reranking run in Pinecone; only the tokenizers are cached locally (app/llm/tokens.py):
# bge-reranker-v2-m3 sizes chunks, o200k_base counts the LLM budget (Gemini has no local tokenizer).
RUN mkdir -p "$TIKTOKEN_CACHE_DIR" "$HF_HOME" \
    && python -c "import tiktoken; from tokenizers import Tokenizer; tiktoken.get_encoding('o200k_base'); Tokenizer.from_pretrained('BAAI/bge-reranker-v2-m3')" \
    && chmod -R a+rX /opt/cache
ENV HF_HUB_OFFLINE=1

COPY --chown=1000:1000 app ./app
COPY --chown=1000:1000 data ./data
USER 1000

# Render tells the service which port to listen on through $PORT (10000 by default).
EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --no-access-log --no-server-header --timeout-graceful-shutdown 30"]
