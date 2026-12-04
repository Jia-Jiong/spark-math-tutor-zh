"""Bound the eager attention score workspace for sharded Spark teacher inference."""

import hashlib
import inspect
import sys
from functools import lru_cache, wraps
from types import SimpleNamespace

import torch


# Per kernel call. The mask, KV cache, repeated KV heads and output use additional memory.
SCORE_WORKSPACE_BYTES = 128 * 1024 * 1024
# SHA-256 of the released Spark helper body including its signature. A different
# model implementation keeps its own rotary calculation.
SPARK_ROPE_SOURCE_SHA = "d318cee14774a60441b44f5db7d0bcc6e1aed0a714f170430bf227b3a09b0583"


def _cache_rope_frequencies(original):
    @lru_cache(maxsize=8)
    def inverse_frequencies(width, theta, device):
        # Keep Spark's FP32 CPU arithmetic; transfer only the finished constants.
        exponents = torch.arange(0, width, 2, dtype=torch.int64, device="cpu").float() / width
        return (1.0 / (theta ** exponents)).to(device)

    @wraps(original)
    def compute(positions, head_dim, rope_theta, partial_rotary_factor=1.0, device="cpu"):
        if torch.is_grad_enabled():
            return original(positions, head_dim, rope_theta, partial_rotary_factor, device)
        inv_freq = inverse_frequencies(int(head_dim * partial_rotary_factor), rope_theta, device)
        angles = torch.outer(positions.to(device=device, dtype=torch.float32), inv_freq)
        angles = torch.cat([angles, angles], dim=-1)
        return angles.cos(), angles.sin()

    compute._spark_cached_frequencies = True
    return compute


def _bounded_eager(original, repeat_kv, workspace_bytes):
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
        # All query blocks read the same K/V. Spark's eager function otherwise
        # expands grouped KV heads into two full tensors for every block.
        if module.num_key_value_groups > 1:
            key = repeat_kv(key, module.num_key_value_groups)
            value = repeat_kv(value, module.num_key_value_groups)
            module = SimpleNamespace(num_key_value_groups=1, training=module.training)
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
        wrapper = _bounded_eager(implementation.eager_attention_forward, implementation.repeat_kv, SCORE_WORKSPACE_BYTES)
        wrapper._spark_prefill_wrapper = True
        implementation.eager_attention_forward = wrapper
    rotary = getattr(implementation, "compute_rope_cos_sin", None)
    if rotary is not None and not getattr(rotary, "_spark_cached_frequencies", False):
        try:
            source = inspect.getsource(rotary).strip().encode()
        except (OSError, TypeError):
            source = b""
        if hashlib.sha256(source).hexdigest() == SPARK_ROPE_SOURCE_SHA:
            implementation.compute_rope_cos_sin = _cache_rope_frequencies(rotary)
    for attention in attentions:
        attention._spark_prefill_only = True
