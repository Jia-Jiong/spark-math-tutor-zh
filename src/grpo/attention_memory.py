"""Bound score-matrix memory in the released Spark trainer's eager attention."""

from functools import wraps
import os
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



def _rope_tiles(x, max_float32_bytes):
    batch, heads, tokens, width = x.shape
    head_tokens = max(1, max_float32_bytes // (4 * batch * width))
    head_step = min(heads, head_tokens)
    token_step = max(1, head_tokens // head_step)
    for h in range(0, heads, head_step):
        for t in range(0, tokens, token_step):
            yield slice(h, h + head_step), slice(t, t + token_step)


def _positions(table, tokens):
    return table if table.size(0) == 1 else table[tokens]


class _TiledRotary(torch.autograd.Function):
    """Apply the released forward per tile and its transpose to the input gradient."""
    @staticmethod
    def forward(ctx, x, cos, sin, original, max_float32_bytes):
        ctx.save_for_backward(cos, sin)
        ctx.max_float32_bytes = max_float32_bytes
        result = torch.empty_like(x)
        for h, t in _rope_tiles(x, max_float32_bytes):
            result[:, h, t, :] = original(x[:, h, t, :], _positions(cos, t), _positions(sin, t))
        return result

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        width = cos.size(-1)
        half = width // 2
        dx = torch.empty_like(grad)
        for h, t in _rope_tiles(grad, ctx.max_float32_bytes):
            g = grad[:, h, t, :]
            c, s = _positions(cos, t), _positions(sin, t)
            # rotate_half([a,b]) = [-b,a]. Apply the transposed 2x2 rotation,
            # keeping distinct trig coefficients for the two halves.
            ga, gb = g[..., :half].float(), g[..., half:width].float()
            block = dx[:, h, t, :]
            block[..., :half] = ga * c[..., :half] + gb * s[..., half:]
            block[..., half:width] = gb * c[..., half:] - ga * s[..., :half]
            block[..., width:] = g[..., width:]
        return dx, None, None, None, None


def _bounded_rotary(original, max_float32_bytes=8 * 1024 * 1024):
    @wraps(original)
    def forward(x, cos, sin):
        # The released Spark tables are constants computed from cache positions.
        # Retain native autograd for callers that differentiate the tables.
        if (x.numel() * 4 <= max_float32_bytes or x.ndim != 4 or
                x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or
                cos.requires_grad or sin.requires_grad or cos.ndim != 2 or sin.ndim != 2 or
                cos.size(-1) != sin.size(-1) or cos.size(-1) % 2 or
                cos.size(-1) > x.size(-1) or cos.size(0) not in (1, x.size(2)) or
                sin.size(0) not in (1, x.size(2))):
            return original(x, cos, sin)
        return _TiledRotary.apply(x, cos, sin, original, max_float32_bytes)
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
    if (os.getenv("SPARK_FORMAL_RESUME") == "1" and
            int(os.getenv("SPARK_TRAIN_MEMORY_LEVEL", "0")) > 0 and
            not getattr(implementation.apply_rotary_pos_emb, "_spark_training_wrapper", False)):
        rope = _bounded_rotary(implementation.apply_rotary_pos_emb)
        rope._spark_training_wrapper = True
        implementation.apply_rotary_pos_emb = rope
    for layer in layers:
        layer.self_attn._spark_train_attention_bytes = workspace_bytes
