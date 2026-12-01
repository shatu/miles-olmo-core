import types

import pytest

from miles.backends.core_utils import emo_compat


def _h269_like(**overrides):
    values = dict(
        model_type="olmo3moe",
        n_routed_experts=256,
        num_experts_per_tok=8,
        emo_min_document_expert_pool=8,
        emo_max_document_expert_pool=256,
        emo_eval_document_expert_pool=256,
        emo_eos_token_id=100257,
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


def test_a_config_without_emo_is_returned_unchanged():
    hf = types.SimpleNamespace(model_type="olmo3moe", n_routed_experts=256)
    assert emo_compat.without_global_emo(hf) is hf


def test_emo_fields_set_to_none_count_as_absent():
    hf = _h269_like(
        emo_min_document_expert_pool=None,
        emo_max_document_expert_pool=None,
        emo_eval_document_expert_pool=None,
        emo_eos_token_id=None,
    )
    assert emo_compat.without_global_emo(hf) is hf


def test_an_eval_pool_spanning_every_expert_is_stripped_from_a_copy():
    hf = _h269_like()
    stripped = emo_compat.without_global_emo(hf)
    assert stripped is not hf
    for name in emo_compat.EMO_FIELDS:
        assert not hasattr(stripped, name)
        assert hasattr(hf, name)  # the original, used for HF export, keeps its metadata
    assert stripped.n_routed_experts == 256 and stripped.num_experts_per_tok == 8


def test_a_smaller_eval_pool_is_refused():
    with pytest.raises(NotImplementedError, match="64 of 256"):
        emo_compat.without_global_emo(_h269_like(emo_eval_document_expert_pool=64))


def test_emo_without_an_eval_pool_is_refused():
    with pytest.raises(NotImplementedError):
        emo_compat.without_global_emo(_h269_like(emo_eval_document_expert_pool=None))


def test_the_expert_count_may_come_from_num_experts():
    hf = _h269_like(n_routed_experts=None, num_experts=256)
    assert not hasattr(emo_compat.without_global_emo(hf), "emo_eval_document_expert_pool")
