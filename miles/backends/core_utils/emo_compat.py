"""Build EMo checkpoints whose evaluation pool spans every expert as ordinary MoE models.

EMo (document expert pools) restricts each training document to a pool of routed experts. Olmo 3.5 checkpoints such
as ledger H269's carry its metadata (emo_min/max/eval_document_expert_pool, emo_eos_token_id), and the pinned OLMo-core
MoE builder refuses any config that has it. The checkpoint's own HF code is inference-only and says that export requires
the evaluation pool to span every expert, "which is equivalent to ordinary global top-k routing"; the SGLang engines
serve it that way. RL must score the distribution the engines sample from, so when the evaluation pool covers all
routed experts the trainer builds the model from a copy of the HF config without the EMo fields. A smaller evaluation
pool is a different model and still fails.
"""

import copy

from miles.utils import logger_utils

logger = logger_utils.setup_logger(__name__)

EMO_FIELDS = (
    "emo_min_document_expert_pool",
    "emo_max_document_expert_pool",
    "emo_eval_document_expert_pool",
    "emo_eos_token_id",
)


def _routed_experts(hf) -> int | None:
    for name in ("n_routed_experts", "num_experts", "num_local_experts"):
        value = getattr(hf, name, None)
        if value:
            return int(value)
    return None


def without_global_emo(hf):
    """``hf`` itself when it has no EMo metadata, else a copy without it if routing is global top-k at inference."""
    present = [name for name in EMO_FIELDS if getattr(hf, name, None) is not None]
    if not present:
        return hf
    pool = getattr(hf, "emo_eval_document_expert_pool", None)
    experts = _routed_experts(hf)
    if pool is None or experts is None or int(pool) < experts:
        raise NotImplementedError(
            f"EMo with an evaluation pool of {pool} of {experts} routed experts is not global top-k routing; "
            "only checkpoints whose evaluation pool spans every expert can be trained as ordinary MoE models"
        )
    stripped = copy.deepcopy(hf)
    for name in EMO_FIELDS:
        if hasattr(stripped, name):
            delattr(stripped, name)
    logger.warning(
        "Building the MoE model without EMo metadata (%s): the evaluation pool spans all %d experts, which is "
        "global top-k routing, as the engines serve it",
        ", ".join(f"{name}={getattr(hf, name)}" for name in present),
        experts,
    )
    return stripped
