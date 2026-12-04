"""Stable classroom identity for one sampled batch (including archived batches)."""


def index_trajectories(batch_id, conversations):
    return {f"{batch_id}:{i}": conv for i, conv in enumerate(conversations)}


def resolve_trajectories(index, ids):
    # Preserve requested order, including repeated IDs. Unknown/stale IDs must fail.
    return [index[uid] for uid in ids]
