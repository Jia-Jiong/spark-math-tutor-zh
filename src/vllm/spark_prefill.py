"""Bound the eager attention score workspace for sharded Spark teacher inference."""

import sys
from functools import wraps

import torch


# Per kernel call. The mask, KV cache, repeated KV heads and output use additional memory.
SCORE_WORKSPACE_BYTES = 128 * 1024 * 1024


def _bounded_eager(original, workspace_bytes):
    @wraps(original)
    def forward(module, query, key, value, attention_mask=None, **kwargs):
        q_length = query.shape[-2]
        # Eager Spark materializes BF16 logits and a float32 softmax temporary.
        # Reserve space for overlapping intermediates as well as their converted outputs.
        row_bytes = query.size(0) * query.size(1) * key.size(-2) * (8 + 2 * query.element_size())
        chunk = max(1, workspace_bytes // max(1, row_bytes))
        if (q_length <= chunk or module.training or torch.is_grad_enabled()
                or not getattr(module, "_spark_prefill_only", False)):
            return original(module, query, key, value, attention_mask=attention_mask, **kwargs)

        # The released decoder reads only the first result of self_attn. Each softmax
        # still sees the full key axis and the same additive padding/causal/sliding mask.
        out = query.new_empty((*query.shape[:-1], value.size(-1)))
        for start in range(0, q_length, chunk):
            end = min(start + chunk, q_length)
            mask = attention_mask
            if mask is not None and mask.shape[-2] != 1:
                mask = mask[..., start:end, :]
            block, weights = original(module, query[..., start:end, :], key, value,
                                      attention_mask=mask, **kwargs)
            out[..., start:end, :].copy_(block)
            del weights, block
        return out, None

    return forward


def enable_bounded_prefill(model):
    attentions = [layer.self_attn for layer in model.model.layers]
    implementation = sys.modules[type(attentions[0]).__module__]
    if not getattr(implementation.eager_attention_forward, "_spark_prefill_wrapper", False):
        wrapper = _bounded_eager(implementation.eager_attention_forward, SCORE_WORKSPACE_BYTES)
        wrapper._spark_prefill_wrapper = True
        implementation.eager_attention_forward = wrapper
    for attention in attentions:
        attention._spark_prefill_only = True
