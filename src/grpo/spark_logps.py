"""Compute Spark's next-token scores without materializing a transcript-sized vocabulary tensor."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from trl.trainer.utils import selective_log_softmax


def _project_logps(hidden, weight, targets, temperature):
    # Match the released tied Spark head, temperature scaling and the trainer's dtype rules.
    logits = F.linear(hidden, weight) / temperature
    return selective_log_softmax(logits, targets)


def spark_token_logps(spark, temperature, input_ids, attention_mask, logits_to_keep):
    hidden = spark.model(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state
    hidden = hidden[:, :-1, :][:, -logits_to_keep:, :]
    targets = input_ids[:, -logits_to_keep:]
    # Access the tied embedding inside the outer model's forward so ZeRO-3 owns its
    # gather, external-parameter tracking and backward lifetime, as in Spark's forward.
    weight = spark.model.embedding.weight
    parts = []
    for start in range(0, targets.size(1), 128):
        states = hidden[:, start:start + 128, :]
        labels = targets[:, start:start + 128]
        if torch.is_grad_enabled():
            # Recompute vocabulary projections on backward. Keeping every chunk's
            # saved log-softmax would still consume B * sequence * vocabulary memory.
            scores = checkpoint(
                _project_logps, states, weight, labels, temperature,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            scores = _project_logps(states, weight, labels, temperature)
        parts.append(scores)
    return torch.cat(parts, dim=1)
