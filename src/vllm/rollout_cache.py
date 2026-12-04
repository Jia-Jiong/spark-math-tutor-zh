"""Atomic completed-call replay, scoped to a screened GRPO training batch and its policy."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

CURRENT = ContextVar("formal_classroom_batch", default=None)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=512)
def file_digest(path, inode, size, modified, changed):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint_model(path):
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file() and
                   (p.suffix in {".safetensors", ".json", ".py", ".txt", ".jinja", ".model"}
                    or p.match("pytorch_model*.bin")))
    if not any(p.suffix in {".bin", ".safetensors"} for p in files):
        raise ValueError(f"Missing classroom weights: {path}")
    hashes = {}
    for p in files:
        real = p.resolve()
        stat = real.stat()
        hashes[p.name] = file_digest(real, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return digest(hashes)


@lru_cache(maxsize=4)
def training_pairs(path, expected_sha):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        pairs = set()
        for raw in f:
            sha.update(raw)
            row = json.loads(raw)
            pairs.add((row["problem"], str(row["answer"])))
    if sha.hexdigest() != expected_sha:
        raise ValueError("Classroom training split differs from its recorded hash")
    return pairs


@contextmanager
def training_batch(classroom, problems, answers, meta):
    if not os.environ.get("SPARK_FORMAL_RESUME") or meta:
        yield
        return
    teacher = classroom.teacher_model
    arm = teacher.policy_dir.parent
    if arm.name not in ("spark_tutorrl", "spark_grpo_zero"):
        yield
        return
    sha = (arm / "evaluated-train.sha256").read_text().strip()
    pairs = training_pairs(Path(os.environ["TUTORRL_ZH_TRAIN_DIR"]) / "train.jsonl", sha)
    if not all(pair in pairs for pair in zip(problems, answers, strict=True)):
        raise ValueError("Formal training batch contains an unregistered problem or answer")
    policy = Path(teacher.model_path())
    engines = {key: getattr(classroom, key + "_model") for key in ("teacher", "student", "judge")}
    identities = {role: dict(model=fingerprint_model(policy if role == "teacher" else engine.base),
                             tokenizer_base=str(Path(engine.base).resolve()), thinking=engine.disable_thinking,
                             replicas=engine.replicas, shards=engine.shards, tp=engine.settings["tensor_parallel_size"])
                  for role, engine in engines.items()}
    # The teacher uses the original tokenizer when loading an updated checkpoint.
    identities["teacher"]["base"] = fingerprint_model(teacher.base)
    key = digest(dict(protocol=1, split=sha, arm=arm.name, step=policy.name, roles=identities,
                      native_batch=os.environ.get("SPARK_NATIVE_BATCH"), problems=problems, answers=answers))
    folder = arm / "rollout-cache" / policy.name / key
    folder.mkdir(parents=True, exist_ok=True)
    # Keep enough provenance to explain a cache miss without storing a second
    # copy of the training questions. The identity format and cache key stay stable.
    manifest = folder / "identity.json"
    if not manifest.exists():
        with NamedTemporaryFile("w", dir=folder, delete=False) as staging:
            json.dump(dict(key=key, split=sha, arm=arm.name, step=policy.name, roles=identities,
                           question_order=digest(problems), answer_order=digest(answers),
                           native_batch=os.environ.get("SPARK_NATIVE_BATCH")),
                      staging, ensure_ascii=False, sort_keys=True)
            staging.flush()
            os.fsync(staging.fileno())
        os.replace(staging.name, manifest)
    token = CURRENT.set((folder, {id(engine): role for role, engine in engines.items()}, Counter()))
    try:
        yield folder.name
    finally:
        CURRENT.reset(token)


def call_path(engine, messages, params):
    batch = CURRENT.get()
    if batch is None:
        return None
    folder, roles, counters = batch
    role = roles[id(engine)]
    counters[role] += 1
    key = digest([folder.name, role, counters[role], messages, params])
    return folder / f"{role}-{counters[role]:03d}-{key}.json.gz"


def read(path, count, n):
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    groups = obj["outputs"]
    if (obj["key"] != path.name or digest(groups) != obj["sha256"] or len(groups) != count
            or any(not isinstance(group, list) or len(group) != n or
                   any(not isinstance(text, str) for text in group) for group in groups)):
        raise ValueError(f"Damaged classroom cache: {path}")
    return groups


def write(path, outputs):
    with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        tmp = Path(staging.name)
        try:
            with gzip.GzipFile(fileobj=staging, mode="wb", compresslevel=1) as packed:
                payload = dict(key=path.name, outputs=outputs, sha256=digest(outputs))
                packed.write(json.dumps(payload, ensure_ascii=False).encode())
            staging.flush()
            os.fsync(staging.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
