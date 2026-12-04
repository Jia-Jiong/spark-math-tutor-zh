"""Compute Spark's next-token scores without materializing a transcript-sized vocabulary tensor."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _project_logps(hidden, weight, targets, temperature):
    # Match the released tied Spark head, temperature scaling and the trainer's dtype rules.
    logits = F.linear(hidden, weight) / temperature
    # Spark trains in BF16. TRL's selective_log_softmax uses this same
    # log_softmax + gather path for BF16. For FP32, preserve TRL's selected
    # logit minus logsumexp to avoid retaining a full extra vocabulary tensor.
    selected = targets.unsqueeze(-1)
    if logits.dtype in (torch.float32, torch.float64):
        return logits.gather(-1, selected).squeeze(-1) - logits.logsumexp(-1)
    return F.log_softmax(logits, dim=-1).gather(-1, selected).squeeze(-1)


def spark_token_logps(spark, temperature, input_ids, attention_mask, logits_to_keep, target_mask=None):
    hidden = spark.model(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state
    hidden = hidden[:, :-1, :][:, -logits_to_keep:, :]
    targets = input_ids[:, -logits_to_keep:]
    if target_mask is not None:
        if target_mask.shape != targets.shape or target_mask.dtype != torch.bool:
            raise ValueError("Spark target_mask must select positions in the next-token targets")
        # The Transformer still sees the whole transcript. Only the vocabulary
        # projection is independent per position, so that step can skip other roles.
        states_to_score = hidden[target_mask].unsqueeze(0)
        if states_to_score.size(1) == 0:
            return hidden.sum(dim=-1) * 0
        hidden = states_to_score
        targets = targets[target_mask].unsqueeze(0)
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
    scores = torch.cat(parts, dim=1)
    if target_mask is None:
        return scores
    return scores.new_zeros(target_mask.shape).masked_scatter(target_mask, scores.reshape(-1))
