"""Offload Spark's FP32 residual saved at each decoder checkpoint boundary."""

from functools import partial, wraps

import torch
from torch.utils.checkpoint import checkpoint


def _restore_checkpoint_input(value):
    if isinstance(value, tuple):
        device, tensor = value
        return tensor.to(device)
    return value


def enable_spark_checkpoint_offload(model, min_bytes=16 * 1024 * 1024):
    backbone = model.model
    original = backbone._gradient_checkpointing_func
    if (
        model.config.model_type != "spark2_5"
        or not backbone.gradient_checkpointing
        or not isinstance(original, partial)
        or original.func is not checkpoint
        or original.keywords.get("use_reentrant") is not True
    ):
        raise RuntimeError("FP32 residual offload requires the Spark reentrant decoder checkpoint")
    hidden_width = model.config.hidden_size

    @wraps(original)
    def run(layer, hidden, *other_inputs):
        if (
            not torch.is_grad_enabled()
            or not hidden.requires_grad
            or hidden.dtype != torch.float32
            or hidden.ndim != 3
            or hidden.shape[-1] != hidden_width
            or hidden.numel() * hidden.element_size() < min_bytes
        ):
            return original(layer, hidden, *other_inputs)

        # Keep metadata only in the hook closure. Holding 'hidden' there would
        # keep its GPU storage alive until backward even after the CPU copy.
        address, shape = hidden.data_ptr(), hidden.shape
        copied = False

        def pack(tensor):
            nonlocal copied
            if tensor.shape == shape and tensor.data_ptr() == address:
                copied = True
                return tensor.device, tensor.detach().to("cpu", copy=True)
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, _restore_checkpoint_input):
            result = original(layer, hidden, *other_inputs)
        if not copied:
            raise RuntimeError("Spark checkpoint did not save its expected FP32 residual")
        return result

    backbone._gradient_checkpointing_func = run
