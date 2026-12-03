"""Bound score-matrix memory in the released Spark trainer's eager attention."""

from functools import wraps
import sys
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint


def _bounded_attention(original, repeat_kv):
    @wraps(original)
    def forward(module, query, key, value, attention_mask=None, **kwargs):
        budget = getattr(module, "_spark_train_attention_bytes", None)
        if not budget or (module.training and kwargs.get("dropout", 0)):
            return original(module, query, key, value, attention_mask=attention_mask, **kwargs)

        # Allow room for overlapping BF16 scores, the FP32 softmax and its gradient.
        row_bytes = query.size(0) * query.size(1) * key.size(-2) * (12 + 3 * query.element_size())
        block_size = max(1, budget // row_bytes)
        if query.size(-2) <= block_size:
            return original(module, query, key, value, attention_mask=attention_mask, **kwargs)

        # Expand KV heads once per layer. The original routine reads only these two
        # module attributes; num_key_value_groups=1 makes its own repeat_kv a no-op.
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)
        expanded = SimpleNamespace(num_key_value_groups=1, training=module.training)

        def attend(q, k, v, mask):
            output, _ = original(expanded, q, k, v, attention_mask=mask, **kwargs)
            return output

        outputs = []
        for start in range(0, query.size(-2), block_size):
            end = min(start + block_size, query.size(-2))
            q = query[..., start:end, :]
            mask = attention_mask
            if mask is not None and mask.size(-2) != 1:
                mask = mask[..., start:end, :]
            if torch.is_grad_enabled():
                # Recompute each query block with its unmodified full key dimension.
                # Saving each block's softmax output would defeat the backward bound.
                out = checkpoint(attend, q, key, value, mask, use_reentrant=False,
                                 preserve_rng_state=False)
            else:
                out = attend(q, key, value, mask)
            outputs.append(out)
        # The Spark decoder discards attention weights; it consumes only this output.
        return torch.cat(outputs, dim=-2), None
    return forward


def enable_bounded_spark_training(model, workspace_bytes=256 * 1024 * 1024):
    if model.config.model_type != "spark2_5":
        return
    layers = model.model.layers
    implementation = sys.modules[type(layers[0].self_attn).__module__]
    if not getattr(implementation.eager_attention_forward, "_spark_training_wrapper", False):
        wrapper = _bounded_attention(implementation.eager_attention_forward, implementation.repeat_kv)
        wrapper._spark_training_wrapper = True
        implementation.eager_attention_forward = wrapper
    for layer in layers:
        layer.self_attn._spark_train_attention_bytes = workspace_bytes
