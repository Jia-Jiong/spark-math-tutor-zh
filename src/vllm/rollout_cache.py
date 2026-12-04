"""Atomic completed-call replay, scoped to a screened GRPO training batch and its policy."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.utils.classroom_language import prompt_path

CURRENT = ContextVar("formal_classroom_batch", default=None)
REPLAY_CALLS = ContextVar("formal_student_teacher_calls", default=None)
REPLAY_ROLES = ("teacher", "student")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=512)
def file_digest(path, inode, size, modified, changed):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint_model(path, *, verify_training_judge=False):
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
    if verify_training_judge:
        from src.utils.training_judge import WEIGHT_MANIFEST_SHA256

        if digest({name: sha for name, sha in hashes.items() if name.endswith(".safetensors")}) != WEIGHT_MANIFEST_SHA256:
            raise ValueError(f"Judge weight hashes differ from the pinned FP8 release: {path}")
    return digest(hashes)


@lru_cache(maxsize=4)
def training_pairs(path, expected_sha):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        pairs = set()
        for raw in f:
            sha.update(raw)
            row = json.loads(raw)
            pairs.add((row["problem"], str(row["answer"]), row.get("lang")))
    if sha.hexdigest() != expected_sha:
        raise ValueError("Classroom training split differs from its recorded hash")
    return pairs


@lru_cache(maxsize=64)
def _prompt_file_hash(path, mtime_ns, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_revision(cfg, *, judges=False):
    if judges:
        paths = dict(cfg.judges_rules_prompts_paths)
    else:
        paths = dict(cfg.student_personas_prompts_paths)
        for key in ("teacher_prompt_path", "student_initial_attempt_prompt_path",
                    "initial_attempt_wrapper_prompt_path", "student_attempt_prompt_path",
                    "student_final_prompt_path"):
            paths[key] = getattr(cfg, key)
    hashes = {}
    for role, pattern in paths.items():
        for lang in ("en", "zh"):
            path = Path(prompt_path(pattern, lang))
            stat = path.stat()
            hashes[f"{role}/{lang}"] = _prompt_file_hash(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    return digest(hashes if judges else [hashes, list(cfg.student_names), list(cfg.student_names_en or []), cfg.use_thinking])


@lru_cache(maxsize=1)
def pinned_judge_release():
    from src.utils.training_judge import REPO, WEIGHT_MANIFEST_SHA256

    revisions = Path(__file__).resolve().parents[2] / "config/spark/revisions.json"
    return {"repo": REPO, "revision": json.loads(revisions.read_text())[REPO],
            "weights_sha256": WEIGHT_MANIFEST_SHA256}


@contextmanager
def training_batch(classroom, problems, answers, meta, languages=None):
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
    if languages is None:
        languages = [None] * len(problems)
    if not all(row in pairs for row in zip(problems, answers, languages, strict=True)):
        raise ValueError("Formal training batch contains an unregistered (problem, answer, language)")
    policy = Path(teacher.model_path())
    engines = {key: getattr(classroom, key + "_model") for key in ("teacher", "student", "judge")}
    identities = {}
    for role, engine in engines.items():
        if role == "judge" and os.getenv("SPARK_JUDGE_PREP_STATUS"):
            # Teachers and students can generate/cache while these weights are downloading.
            # The first judge call binds its outputs to the actual verified model fingerprint.
            model = pinned_judge_release()
        else:
            model = fingerprint_model(policy if role == "teacher" else engine.base,
                                      verify_training_judge=role == "judge" and classroom.generation_cfg.unanimous_style)
        identities[role] = dict(model=model, tokenizer_base=str(Path(engine.base).resolve()),
                                thinking=engine.disable_thinking, replicas=engine.replicas,
                                shards=engine.shards, tp=engine.settings["tensor_parallel_size"])
    # The teacher uses the original tokenizer when loading an updated checkpoint.
    identities["teacher"]["base"] = fingerprint_model(teacher.base)
    prompt_sha = prompt_revision(classroom.generation_cfg)
    judge_sha = prompt_revision(classroom.generation_cfg, judges=True)
    protocol = dict(protocol=2, lang_order=digest(languages), classroom_prompts=prompt_sha,
                    judge_prompts=judge_sha, post_attempts=classroom.generation_cfg.number_student_attempts)
    key = digest(dict(**protocol, split=sha, arm=arm.name, step=policy.name, roles=identities,
                      native_batch=os.environ.get("SPARK_NATIVE_BATCH"), problems=problems, answers=answers))
    folder = arm / "rollout-cache" / policy.name / key
    folder.mkdir(parents=True, exist_ok=True)
    # Keep enough provenance to explain a cache miss without storing a second
    # copy of the training questions. The identity format and cache key stay stable.
    manifest = folder / "identity.json"
    if not manifest.exists():
        with NamedTemporaryFile("w", dir=folder, delete=False) as staging:
            json.dump(dict(key=key, **protocol, split=sha, arm=arm.name, step=policy.name, roles=identities,
                           question_order=digest(problems), answer_order=digest(answers),
                           native_batch=os.environ.get("SPARK_NATIVE_BATCH")),
                      staging, ensure_ascii=False, sort_keys=True)
            staging.flush()
            os.fsync(staging.fileno())
        os.replace(staging.name, manifest)
    token = CURRENT.set((folder, {id(engine): role for role, engine in engines.items()}, Counter()))
    calls = {role: [] for role in REPLAY_ROLES} if arm.name == "spark_tutorrl" else None
    calls_token = REPLAY_CALLS.set(calls)
    try:
        yield folder.name
        if calls is not None:
            from tutor_eval.io import save
            save(folder / "replay-calls.json", calls)
    finally:
        REPLAY_CALLS.reset(calls_token)
        CURRENT.reset(token)


def call_path(engine, messages, params, *, verified_judge=None):
    batch = CURRENT.get()
    if batch is None:
        return None
    folder, roles, counters = batch
    role = roles[id(engine)]
    counters[role] += 1
    identity = [folder.name, role, counters[role], messages, params]
    if verified_judge is not None:
        identity.append(verified_judge)
    key = digest(identity)
    filename = f"{role}-{counters[role]:03d}-{key}.json.gz"
    calls = REPLAY_CALLS.get()
    if calls is not None and role in calls:
        calls[role].append(filename)
    return folder / filename


def completed_replay_source(arm, step, trajectory_ids, token_sequences):
    """Bind the optimizer update to the actual batch returned by the classroom server."""
    key = trajectory_ids[0].partition(":")[0] if trajectory_ids else ""
    if not re.fullmatch(r"[0-9a-f]{64}", key) or trajectory_ids != [f"{key}:{i}" for i in range(len(trajectory_ids))]:
        raise ValueError("Incomplete or unordered C trajectory identities")
    if len(token_sequences) != len(trajectory_ids):
        raise ValueError("C token batch and trajectory counts differ")
    folder = Path(arm) / "rollout-cache" / f"checkpoint-{step}" / key
    calls = json.loads((folder / "replay-calls.json").read_text())
    return {"batch": key, "calls": calls, "calls_sha256": digest(calls), "tokens_sha256": digest(token_sequences)}


def archived_replay_calls(archive, step, expected):
    policy = f"checkpoint-{step}"
    root = Path(archive) / "rollout-cache" / policy
    update = Path(archive) / "curve" / f"{step + 1:06d}.json"
    if not update.is_file():
        raise ValueError(f"C has no completed optimizer update for {policy}")
    record = json.loads(update.read_text()).get("c_classroom")
    if record is not None:
        key = record["batch"]
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Invalid recorded C batch ID")
        paths = [root / key / "identity.json"]
    else:
        # Earlier bilingual C runs did not record a batch ID in the training curve.
        paths = root.glob("*/identity.json")
    matches = []
    for path in paths:
        row = json.loads(path.read_text())
        if row.get("key") == path.parent.name and all(row.get(k) == v for k, v in expected.items()):
            matches.append(path.parent)
    if len(matches) != 1:
        raise ValueError(f"Expected one completed C batch matching B step {step}, found {matches}")
    folder = matches[0]
    if record is None:
        calls = {role: sorted(p.name for p in folder.glob(f"{role}-*.json.gz")) for role in REPLAY_ROLES}
    else:
        calls = record["calls"]
        if digest(calls) != record["calls_sha256"]:
            raise ValueError("C replay call list failed checksum")
    if set(calls) != set(REPLAY_ROLES):
        raise ValueError("Incomplete C teacher/student call list")
    for role, names in calls.items():
        if not isinstance(names, list) or not names or any(
            not re.fullmatch(rf"{role}-{i:03d}-[0-9a-f]{{64}}\.json\.gz", name)
            for i, name in enumerate(names, start=1)
        ):
            raise ValueError(f"Incomplete or ambiguous C {role} calls at {folder}")
    files = {role: iter([folder / name for name in names]) for role, names in calls.items()}
    return folder, files, record["tokens_sha256"] if record is not None else None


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


def save_vote_ledger(conversations):
    batch = CURRENT.get()
    if batch is None:
        return
    folder = batch[0]
    path = folder / "vote-ledger.json"
    rows = []
    for index, conv in enumerate(conversations):
        rows.append({
            "trajectory_id": f"{folder.name}:{index}",
            "votes": {rule: [{"decision": v.decision.value, "reasoning": v.reasoning} for v in votes]
                      for rule, votes in conv.judge_decisions.items()},
            "penalty": -conv.generation_cfg.extra_penalty_for_rejected_judges if conv.failed_judges else 0.0,
        })
    with NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf-8") as tmp:
        json.dump(rows, tmp, ensure_ascii=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
