"""Provision the pinned Qwen3.8 FP8 training judge while the first classroom runs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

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


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(value, tmp, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def cached_snapshot(revision, snapshot_download):
    """Check a pinned HF Hub cache offline; partial Hub snapshots also have a directory."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(REPO, revision=revision, local_files_only=True))
        verify_weights(cached)
        return cached
    except (LocalEntryNotFoundError, FileNotFoundError, ValueError):
        return None


def prepare_files(path, revision, snapshot_download):
    """Publish a complete pinned snapshot. An interrupted transfer resumes in the same staging directory."""
    from src.vllm.rollout_cache import fingerprint_model

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            # User-provided weights stay untouched, including mismatched or damaged installations.
            verify_weights(path)
            return fingerprint_model(path, verify_training_judge=True)

        cached = cached_snapshot(revision, snapshot_download)
        if cached is not None:
            fingerprint = fingerprint_model(cached, verify_training_judge=True)
            # Keep a stable model directory even if classroom generation starts before publication.
            # Existing projects use the same shared-cache convention for their judge weights.
            with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as tmp:
                links = Path(tmp) / "weights"
                links.mkdir()
                for source in cached.iterdir():
                    if source.is_file():
                        (links / source.name).symlink_to(source.resolve())
                links.rename(path)
            return fingerprint

        staging = path.with_name(f".{path.name}.download-{revision}")
        for attempt in range(3):
            try:
                snapshot_download(REPO, revision=revision, local_dir=str(staging))
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"Judge download interrupted ({type(exc).__name__}); resuming in {staging}",
                      file=sys.stderr, flush=True)
                time.sleep(5 * (attempt + 1))
        verify_weights(staging)
        fingerprint = fingerprint_model(staging, verify_training_judge=True)
        staging.rename(path)  # same filesystem, and replaces at most an empty directory
        return fingerprint


def provision(path, revision, record, status, executable):
    identity = dict(repo=REPO, revision=revision, local_path=str(path))
    try:
        from huggingface_hub import snapshot_download

        fingerprint = prepare_files(path, revision, snapshot_download)
        packages = runtime(path)
        meta = dict(**identity, packages=packages, enable_thinking=False, vllm_python=executable,
                    tensor_parallel_size=4, votes={"leak": "any of 2", "style": "both of 2"})
        if record.exists():
            if json.loads(record.read_text()) != meta:
                raise ValueError("Cannot resume a run with a different training judge")
        else:
            atomic_json(record, meta)
        atomic_json(status, dict(**identity, state="ready", fingerprint=fingerprint))
        print(f"Verified {REPO} for local four-card inference at {path}", flush=True)
    except BaseException as exc:
        atomic_json(status, dict(**identity, state="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


@contextmanager
def background_judge(env, model_root, revision, record):
    override = env.get("SPARK_TRAIN_JUDGE")
    path = Path(override).expanduser() if override and override != REPO else model_root / REPO.split("/")[-1]
    # Keep the canonical local path for all consumers and the recorded provenance.
    path = path.resolve()
    python = env.get("SPARK_TRAIN_JUDGE_PYTHON", env["TUTORRL_ROLLOUT_PYTHON"])
    if not Path(python).is_absolute() or not os.access(python, os.X_OK):
        raise ValueError(f"Judge interpreter must be an executable absolute path: {python}")
    env.update(SPARK_TRAIN_JUDGE=str(path), SPARK_TRAIN_JUDGE_PYTHON=python)
    record.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".judge-prep-", dir=record.parent) as directory:
        status = Path(directory).resolve() / "status.json"
        env["SPARK_JUDGE_PREP_STATUS"] = str(status)
        # Only the download/CPU preflight process sees this empty GPU allocation.
        proc = subprocess.Popen(
            [python, "-m", "src.utils.training_judge", "prepare", str(path), revision,
             str(record.resolve()), str(status), python],
            env=dict(env, CUDA_VISIBLE_DEVICES=""), start_new_session=True,
        )
        identity = dict(repo=REPO, revision=revision, local_path=str(path))

        def watch():
            rc = proc.wait()
            if not status.exists() or json.loads(status.read_text())["state"] == "preparing":
                atomic_json(status, dict(**identity, state="failed", error=f"Judge preparation exited with code {rc}"))

        watcher = threading.Thread(target=watch, name="judge-preparation")
        watcher.start()
        try:
            # The child writes its initial status immediately; wait only for its stdlib startup.
            deadline = time.monotonic() + 60
            while not status.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Judge preparation failed to initialise within 60 seconds")
                time.sleep(0.1)
            if (initial := json.loads(status.read_text()))["state"] == "failed":
                raise RuntimeError(initial["error"])
            yield
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            watcher.join()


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
    if sys.argv[1] == "prepare":
        path, revision, record, status, executable = sys.argv[2:]
        atomic_json(Path(status), dict(state="preparing", repo=REPO, revision=revision,
                                      local_path=path, prep_pid=os.getpid()))
        provision(Path(path), revision, Path(record), Path(status), executable)
    else:
        print(json.dumps(runtime(Path(sys.argv[1]))))
