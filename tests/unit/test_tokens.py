"""Tokenizer roles and specs (app/llm/tokens.py) and their settings."""
import pytest

from app.config import load_settings
from app.ingestion.chunker import DEFAULT_CHUNKING, ChunkConfig
from app.llm import tokens


@pytest.fixture(autouse=True)
def _reset_roles(monkeypatch):
    monkeypatch.setattr(tokens, "_chunk", None)
    monkeypatch.setattr(tokens, "_prompt", None)


def test_unconfigured_roles_use_the_default_encoding():
    assert tokens.chunk_counter().spec == tokens.prompt_counter().spec == tokens.DEFAULT_SPEC
    assert tokens.count_chunk_tokens("hello world") == 2
    assert tokens.count_prompt_tokens("") == 0


def test_special_token_text_is_counted_not_rejected():
    assert tokens.count_prompt_tokens("before <|endoftext|> after") > 3


def test_configure_sets_each_role_independently():
    tokens.configure("tiktoken:cl100k_base", "tiktoken:o200k_base")
    assert tokens.chunk_counter().spec == "tiktoken:cl100k_base"
    assert tokens.prompt_counter().spec == "tiktoken:o200k_base"


@pytest.mark.parametrize("spec", ["o200k_base", "hf:", "sentencepiece:foo"])
def test_bad_spec_is_refused(spec):
    with pytest.raises(ValueError):
        tokens.load_counter(spec)


def test_configure_fails_fast_and_keeps_previous_roles_on_a_bad_spec():
    tokens.configure("tiktoken:cl100k_base", "tiktoken:o200k_base")
    with pytest.raises(ValueError):
        tokens.configure("tiktoken:cl100k_base", "nope")
    assert tokens.prompt_counter().spec == "tiktoken:o200k_base"


@pytest.mark.parametrize("provider,model,expected", [
    ("openai", "gpt-4.1-mini", "tiktoken:o200k_base"),
    ("openai", "gpt-4", "tiktoken:cl100k_base"),
    ("openai", "some-unknown-model", tokens.DEFAULT_SPEC),
    ("anthropic", "claude-opus-5-5", tokens.DEFAULT_SPEC),
    ("ollama", "hr-llm", tokens.DEFAULT_SPEC),
])
def test_default_prompt_spec_follows_the_provider(provider, model, expected):
    assert tokens.default_prompt_spec(provider, model) == expected


def test_hf_tokenizer_counts_without_truncation():
    """Counts must not be capped by a truncation setting shipped in tokenizer.json."""
    try:
        counter = tokens.load_counter("hf:BAAI/bge-reranker-v2-m3")
    except Exception as exc:  # offline and not cached
        pytest.skip(f"tokenizer unavailable: {exc}")
    assert counter.count("leave " * 20000) >= 20000


def _clear_env(monkeypatch):
    for name in ("LLM_TOKENIZER", "CHUNK_TOKENIZER", "MAX_CORPUS_TOKENS", "LLM_MODEL", "APP_ENV",
                 "CHUNK_TARGET_TOKENS", "CHUNK_MAX_TOKENS", "CHUNK_OVERLAP_TOKENS"):
        monkeypatch.delenv(name, raising=False)


def test_settings_read_tokenizers_and_budget_from_env(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_TOKENIZER", "hf:Qwen/Qwen3-8B-AWQ")
    monkeypatch.setenv("CHUNK_TOKENIZER", "tiktoken:cl100k_base")
    monkeypatch.setenv("MAX_CORPUS_TOKENS", "6000")
    s = load_settings()
    assert (s.llm_tokenizer, s.chunk_tokenizer, s.max_corpus_tokens) == (
        "hf:Qwen/Qwen3-8B-AWQ", "tiktoken:cl100k_base", 6000)


def test_settings_refuse_a_malformed_tokenizer_spec(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("CHUNK_TOKENIZER", "bge-reranker-v2-m3")
    with pytest.raises(ValueError, match="CHUNK_TOKENIZER"):
        load_settings()


def test_production_self_hosted_llm_needs_an_explicit_tokenizer(monkeypatch):
    _clear_env(monkeypatch)
    for name, value in {"LLM_PROVIDER": "ollama", "APP_ENV": "production", "AUTH_MODE": "gateway",
                        "AUTH_GATEWAY_TOKEN": "x" * 40, "PINECONE_API_KEY": "pk", "APP_TODAY": ""}.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="LLM_TOKENIZER"):
        load_settings()
    monkeypatch.setenv("LLM_TOKENIZER", "hf:Qwen/Qwen3-8B-AWQ")
    assert load_settings().llm_tokenizer == "hf:Qwen/Qwen3-8B-AWQ"


def test_settings_read_chunk_sizes_from_env(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert load_settings().chunking == DEFAULT_CHUNKING
    monkeypatch.setenv("CHUNK_TARGET_TOKENS", "256")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "320")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "32")
    assert load_settings().chunking == ChunkConfig(256, 320, 32)


def test_settings_refuse_overlap_not_below_target(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("CHUNK_TARGET_TOKENS", "128")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "128")
    with pytest.raises(ValueError, match="CHUNK_"):
        load_settings()

