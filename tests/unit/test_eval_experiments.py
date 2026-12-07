"""eval/run.py experiment flags: overrides apply, and changed chunking never syncs into the app's namespace."""
from argparse import Namespace

import pytest

from app.ingestion.chunker import ChunkConfig
from eval.run import apply_experiment
from tests.conftest import make_settings


def args(**kw):
    base = dict(experiment="", no_sync=False, chunk_target=None, chunk_max=None, chunk_overlap=None,
                chunk_tokenizer="", rerank_model=None, rerank_min_score=None, top_k=None)
    return Namespace(**{**base, **kw})


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path, tmp_path / "db.sqlite", pinecone_namespace="hr-policies")


def test_no_flags_change_nothing(settings):
    assert apply_experiment(settings, args()) == settings


def test_changed_chunking_without_experiment_is_refused(settings):
    with pytest.raises(ValueError, match="--experiment"):
        apply_experiment(settings, args(chunk_target=256, chunk_max=320))
    with pytest.raises(ValueError, match="--experiment"):
        apply_experiment(settings, args(chunk_tokenizer="tiktoken:cl100k_base"))


def test_changed_chunking_is_allowed_read_only(settings):
    s = apply_experiment(settings, args(chunk_target=256, chunk_max=320, no_sync=True))
    assert s.pinecone_namespace == "hr-policies" and s.chunking.target_tokens == 256


def test_experiment_gets_its_own_namespace_and_overrides(settings):
    s = apply_experiment(settings, args(experiment="t256", chunk_target=256, chunk_max=320, chunk_overlap=32,
                                        rerank_model="", rerank_min_score=0.3))
    assert s.pinecone_namespace == "hr-policies--exp-t256"
    assert s.chunking == ChunkConfig(256, 320, 32)
    assert s.pinecone_rerank_model == "" and s.pinecone_rerank_min_score == 0.3


def test_rerank_only_experiment_needs_no_new_namespace(settings):
    s = apply_experiment(settings, args(rerank_min_score=0.5))
    assert s.pinecone_namespace == "hr-policies" and s.pinecone_rerank_min_score == 0.5


def test_invalid_chunk_combination_is_refused(settings):
    with pytest.raises(ValueError):
        apply_experiment(settings, args(experiment="bad", chunk_target=300, chunk_overlap=300))


def test_top_k_override(settings):
    assert apply_experiment(settings, args(top_k=5)).retrieval_top_k == 5
    assert apply_experiment(settings, args(top_k=0)).retrieval_top_k == 0
    with pytest.raises(ValueError, match="--top-k"):
        apply_experiment(settings, args(top_k=-1))
