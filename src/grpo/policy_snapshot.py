"""Verify a published Spark policy against the exact model used for recovery."""

from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open
import torch


def _read_json(path):
    return json.loads(path.read_bytes())


def _generation(path):
    data = _read_json(path / "generation_config.json")
    if type(data.get("eos_token_id")) is int:
        data["eos_token_id"] = [data["eos_token_id"]]
    for key in ("temperature", "repetition_penalty"):
        data.setdefault(key, 1.0)
    return data


def _open_weights(path, stack):
    files = {p.name for p in path.glob("*.safetensors")}
    index = path / "model.safetensors.index.json"
    weight_map = None
    if index.is_file():
        weight_map = _read_json(index)["weight_map"]
        if not weight_map or set(weight_map.values()) != files:
            raise ValueError(f"Incomplete safetensors shard set in {path}")
    elif files != {"model.safetensors"}:
        raise ValueError(f"Missing safetensors model or shard index in {path}")

    tensors = {}
    for name in sorted(files):
        reader = stack.enter_context(safe_open(path / name, framework="pt", device="cpu"))
        for key in reader.keys():
            if key in tensors or (weight_map is not None and weight_map.get(key) != name):
                raise ValueError(f"Duplicate or misindexed tensor {key} in {path}")
            tensors[key] = reader
    if not tensors or (weight_map is not None and tensors.keys() != weight_map.keys()):
        raise ValueError(f"Incomplete tensor set in {path}")
    return tensors


def verify_published_policy(published, source, step):
    """Raises on uncertain identity. Never writes or executes checkpoint code."""
    published, source = Path(published), Path(source)
    if published.resolve() == source.resolve() or published.name != f"checkpoint-{step}":
        raise ValueError("Invalid policy or recovery path")
    if any(p != published and p.name[11:].isdigit() for p in published.parent.glob("checkpoint-*")):
        raise ValueError("An additional classroom checkpoint needs normal pruning")
    if step and (
        not (source / ".complete").is_file()
        or _read_json(source / "trainer_state.json")["global_step"] != step
    ):
        raise ValueError("Recovery checkpoint is incomplete or has a different trainer step")

    saved, initial = (_read_json(p / "config.json") for p in (published, source))
    if saved.get("model_type") != "spark2_5" or initial.get("model_type") != "spark2_5":
        raise ValueError("Expected the Spark policy")
    # Gradient checkpointing disables use_cache on the published copy. Generation
    # supplies its own cache setting; all architecture and inference fields must match.
    if not isinstance(saved.pop("use_cache"), bool) or not isinstance(initial.pop("use_cache"), bool):
        raise ValueError("Expected an explicit Spark cache flag")
    if saved != initial or _generation(published) != _generation(source):
        raise ValueError("Policy or generation configuration differs")
    code = {p.name for p in source.glob("*.py")}
    if (
        not {"modeling_spark.py", "configuration_spark.py"} <= code
        or code != {p.name for p in published.glob("*.py")}
        or any((published / f).read_bytes() != (source / f).read_bytes() for f in code)
    ):
        raise ValueError("Policy model code differs or is incomplete")
    # The classroom explicitly loads its tokenizer from the frozen base path.
    # Still require the ordinary published files before reusing a directory.
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if not _read_json(published / name):
            raise ValueError(f"Incomplete published {name}")
    if (published / "chat_template.jinja").read_bytes() != (source / "chat_template.jinja").read_bytes():
        raise ValueError("Policy chat template differs")

    with ExitStack() as stack:
        left, right = (_open_weights(p, stack) for p in (published, source))
        if left.keys() != right.keys():
            raise ValueError("Policy tensor names differ")
        for key in left:
            a, b = left[key].get_tensor(key), right[key].get_tensor(key)
            if (
                a.dtype != b.dtype or a.shape != b.shape
                or not torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
            ):
                raise ValueError(f"Policy tensor differs: {key}")
    return len(left)
