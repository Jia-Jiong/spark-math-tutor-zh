"""The clipped GRPO surrogate and diagnostics for autoregressive teacher actions."""

import torch


def grpo_token_terms(logps, old_logps, ref_logps, advantages, epsilon_low, epsilon_high, beta):
    logps = logps.float()
    ratio = (logps - old_logps.float()).exp()
    unclipped = ratio * advantages.unsqueeze(1)
    clipped = ratio.clamp(1 - epsilon_low, 1 + epsilon_high) * advantages.unsqueeze(1)
    loss = -torch.minimum(unclipped, clipped)
    kl = None
    if beta != 0.0:
        delta = ref_logps.float() - logps
        kl = torch.expm1(delta) - delta
        loss = loss + beta * kl
    # PPO takes the lower surrogate. Only a strictly lower clipped surrogate
    # truncates the policy gradient, on opposite sides for positive/negative A.
    return loss, kl, unclipped > clipped


def right_padded_attention(lengths, width):
    return (torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]).int()
