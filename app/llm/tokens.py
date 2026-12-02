"""Token counting with the tokenizer of the model that consumes the text.

Two roles, each configured once at startup (`configure`) and counted with its own tokenizer:

* ``chunk``  - sizes ingestion chunks. Chunks are read by the embedding model and the reranker,
  so they are measured with the tokenizer of the model with the tightest input limit (the
  reranker by default). Counting in a different model's tokens misjudges chunk size: on this
  corpus cl100k_base undercounts bge-reranker-v2-m3 tokens by about 20%.
* ``prompt`` - enforces the corpus budget of every LLM call, so it uses the LLM's tokenizer.

A tokenizer is named by a spec string:

* ``hf:<repo>``        - a Hugging Face ``tokenizer.json`` (e.g. ``hf:Qwen/Qwen3-8B-AWQ``), run with
  the Rust ``tokenizers`` library. Exact for open models (vLLM, Ollama) and for the reranker.
* ``tiktoken:<name>``  - a tiktoken encoding (e.g. ``tiktoken:o200k_base``). Exact for OpenAI models.

Claude and Gemini do not publish a local tokenizer. Their prompt count is an o200k_base estimate;
the budget it guards is a cost and latency control far below their context windows, so an
estimate is acceptable there, and providers' reported usage remains the billing truth.

Tokenizers load eagerly in `configure`, so a missing or unreachable tokenizer fails startup
instead of the first request. Until `configure` runs (unit tests, scripts) both roles use
``tiktoken:o200k_base``, which needs no network once the encoding is cached.
"""
from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Optional, Protocol

log = logging.getLogger(__name__)

DEFAULT_SPEC = "tiktoken:o200k_base"


class TokenCounter(Protocol):
    spec: str

    def count(self, text: str) -> int: ...


class TiktokenCounter:
    def __init__(self, encoding: str) -> None:
        import tiktoken

        self.spec = f"tiktoken:{encoding}"
        self._enc = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        # disallowed_special=(): document text containing "<|endoftext|>" is counted, not rejected.
        return len(self._enc.encode(text, disallowed_special=())) if text else 0


class HFTokenizerCounter:
    def __init__(self, repo: str) -> None:
        from tokenizers import Tokenizer

        self.spec = f"hf:{repo}"
        tok = Tokenizer.from_pretrained(repo)
        # A tokenizer.json may ship with truncation or padding enabled; either would make
        # counts wrong (capped or inflated), so both are switched off.
        tok.no_truncation()
        tok.no_padding()
        self._tok = tok

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids) if text else 0


@lru_cache(maxsize=8)
def load_counter(spec: str) -> TokenCounter:
    """Build (once per spec) the counter a spec string names."""
    kind, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"tokenizer spec must look like 'hf:<repo>' or 'tiktoken:<encoding>', got {spec!r}")
    if kind == "tiktoken":
        return TiktokenCounter(name)
    if kind == "hf":
        return HFTokenizerCounter(name)
    raise ValueError(f"unknown tokenizer kind {kind!r} in {spec!r}; use 'hf' or 'tiktoken'")


def default_prompt_spec(provider: str, model: str) -> str:
    """The LLM tokenizer to use when LLM_TOKENIZER is not set."""
    if provider == "openai":
        import tiktoken

        try:
            return f"tiktoken:{tiktoken.encoding_name_for_model(model)}"
        except KeyError:
            return DEFAULT_SPEC
    # anthropic / gemini: no local tokenizer exists. ollama (any OpenAI-compatible server such as
    # vLLM): the served name is an alias, so the real tokenizer must be named with LLM_TOKENIZER.
    return DEFAULT_SPEC


_lock = threading.Lock()
_chunk: Optional[TokenCounter] = None
_prompt: Optional[TokenCounter] = None


def configure(chunk_spec: str, prompt_spec: str) -> None:
    """Load both tokenizers now. Raises if either cannot be loaded."""
    global _chunk, _prompt
    chunk, prompt = load_counter(chunk_spec), load_counter(prompt_spec)
    with _lock:
        _chunk, _prompt = chunk, prompt
    log.info("tokenizers ready", extra={"chunk_tokenizer": chunk.spec, "prompt_tokenizer": prompt.spec})


def chunk_counter() -> TokenCounter:
    return _chunk or load_counter(DEFAULT_SPEC)


def prompt_counter() -> TokenCounter:
    return _prompt or load_counter(DEFAULT_SPEC)


def count_chunk_tokens(text: str) -> int:
    """Tokens as the embedding model / reranker see them: use for chunk sizing."""
    return chunk_counter().count(text)


def count_prompt_tokens(text: str) -> int:
    """Tokens as the LLM sees them: use for prompt and corpus budgets."""
    return prompt_counter().count(text)
