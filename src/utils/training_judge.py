"""Verify the pinned Qwen3.8 FP8 training judge before launching a classroom."""
import hashlib
import json
from pathlib import Path

REPO = "Qwen/Qwen3.8-27B-FP8"
# Canonical digest of {shard name: official HF LFS SHA-256} at the pinned release.
WEIGHT_MANIFEST_SHA256 = "83f119b875b8961162e7cfe1dcf8ed31ef9469e64f02b330d0add2729df43bf6"
WEIGHT_BYTES = 30_866_866_928
FILES = {
    "config.json": "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc",
    "model.safetensors.index.json": "f0838c766951bdfe76d6afbdb2771a8f67aaa2231dedb3d33cebd817729843a2",
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
}


def verify_weights(path):
    for filename, expected in FILES.items():
        if hashlib.sha256((path / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path / filename} differs from pinned {REPO}")
    shards = list(path.glob("*.safetensors"))
    if len(shards) != 66 or sum(f.stat().st_size for f in shards) != WEIGHT_BYTES:
        raise ValueError(f"Incomplete or unexpected {REPO} weights in {path}")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if not (path / name).is_file():
            raise ValueError(f"Missing judge weight shard {path / name}")


def resolve(override, model_root, revision, snapshot_download):
    path = Path(override).expanduser() if override and override != REPO else model_root / REPO.split("/")[1]
    if not path.is_dir() and (not override or override == REPO):
        path = Path(snapshot_download(REPO, revision=revision, local_files_only=True))
    verify_weights(path)
    return path.resolve()


def runtime(path):
    from importlib.metadata import version
    from packaging.version import Version
    from transformers import AutoTokenizer
    from vllm import ModelRegistry, SamplingParams

    versions = {name: version(name) for name in ("vllm", "transformers", "torch")}
    for name, minimum in (("vllm", "0.17.0"), ("transformers", "5.8.0")):
        if Version(versions[name]) < Version(minimum):
            raise ValueError(f"{REPO} judge requires {name}>={minimum}, found {versions[name]}")
    arches = json.loads((path / "config.json").read_text())["architectures"]
    if not set(arches).intersection(ModelRegistry.get_supported_archs()):
        raise ValueError(f"This vLLM does not register the judge architecture {arches}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    chat = [{"role": "user", "content": "1+1?"}]
    def render(thinking):
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    if not render(False).endswith("<think>\n\n</think>\n\n") or render(False) == render(True):
        raise ValueError("Judge template did not switch to non-thinking mode")
    SamplingParams(n=2, temperature=0.6, seed=42)
    return versions


if __name__ == "__main__":
    import sys
    print(json.dumps(runtime(Path(sys.argv[1]))))
