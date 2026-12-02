"""Screen all frozen questions with eight student samples and one independent teacher answer."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import fcntl
import gzip
from itertools import chain
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import zlib

from . import inference
from .bank import HERE, atomic, digest, line, lock, prepare
from .scoring import classify

SHARDS = 32
ATTEMPTS = {"student": 8, "spark": 1}
TARGET = 10000
DDL = """CREATE TABLE IF NOT EXISTS answers(
    id TEXT NOT NULL, trial INTEGER NOT NULL, outcome TEXT NOT NULL, box TEXT,
    finish TEXT NOT NULL, tokens INTEGER NOT NULL, response BLOB NOT NULL,
    PRIMARY KEY(id,trial)) WITHOUT ROWID"""


def dbpath(out, role, shard):
    return out / f"{role}-{shard:02d}.sqlite"


def read_db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def spec_for(bank, limit, student_tokens, spark_tokens):
    return dict(
        bank=digest(bank),
        limit=limit,
        samples=ATTEMPTS,
        shards=SHARDS,
        student_tokens=student_tokens,
        spark_tokens=spark_tokens,
        student_sampling=dict(temperature=0.6, top_p=1, top_k=50, thinking=False),
        spark_sampling="greedy",
        prompts=inference.INSTRUCTIONS,
        revisions={r: inference.model_spec(r)["revision"] for r in ATTEMPTS},
        code={f: digest(HERE / f) for f in ("scoring.py", "inference.py", "run.py")},
        rule="all nine saved; at least one correct and one wrong student attempt",
    )


def bind(out, spec):
    p = out / "protocol.json"
    if p.exists():
        if json.loads(p.read_text()) != spec:
            raise ValueError(
                "Output directory belongs to a different bank, budget or protocol"
            )
    elif any(out.glob("*.sqlite")):
        raise ValueError("Database present without its protocol.json")
    else:
        with atomic(p) as f:
            f.write(line(spec))


def connect_writer(path, signature):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS protocol(signature TEXT PRIMARY KEY)")
    existing = db.execute("SELECT signature FROM protocol").fetchall()
    if existing and existing != [(signature,)]:
        db.close()
        raise ValueError(f"Protocol differs in {path}")
    db.execute("INSERT OR IGNORE INTO protocol VALUES(?)", (signature,))
    db.execute(DDL)
    db.commit()
    return db


def worker(args, spec):
    role = args.role
    signature = digest(args.out / "protocol.json")
    jobs_by_shard = {}
    connections = {}
    with ExitStack() as resources:
        with args.bank.open() as f:
            for i, record in enumerate(f):
                if i >= spec["limit"]:
                    break
                shard = i % SHARDS
                if shard % args.world == args.rank:
                    jobs_by_shard.setdefault(shard, []).append(json.loads(record))

        def missing():
            for shard, items in jobs_by_shard.items():
                shard_lock = resources.enter_context(
                    (args.out / f"{role}-{shard:02d}.lock").open("a")
                )
                fcntl.flock(shard_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                db = resources.enter_context(
                    closing(connect_writer(dbpath(args.out, role, shard), signature))
                )
                connections[shard] = db
                done = set(db.execute("SELECT id,trial FROM answers"))
                for row in items:
                    row["_shard"] = shard
                    for trial in range(ATTEMPTS[role]):
                        if (row["id"], trial) not in done:
                            yield row, trial

        jobs = missing()
        first = next(jobs, None)
        if first is None:
            return
        todo = chain([first], jobs)
        model = args.models / inference.MODELS[role]
        if role == "student":
            generated = inference.student(
                model, todo, spec["student_tokens"], args.student_batch, args.memory
            )
        else:
            generated = inference.teacher(
                model, todo, spec["spark_tokens"], args.spark_batch
            )
        last = time.monotonic()
        touched = set()
        count = 0
        for row, trial, raw, finish, tokens in generated:
            if finish not in ("stop", "length"):
                raise RuntimeError(f"Unexpected engine termination: {finish}")
            box, outcome = classify(row["problem"], row["answer"], raw, finish)
            db = connections[row["_shard"]]
            db.execute(
                "INSERT INTO answers VALUES(?,?,?,?,?,?,?)",
                (
                    row["id"],
                    trial,
                    outcome,
                    box,
                    finish,
                    tokens,
                    zlib.compress(raw.encode(), 1),
                ),
            )
            touched.add(db)
            count += 1
            if count % 16 == 0 or time.monotonic() - last > 30:
                for conn in touched:
                    conn.commit()
                touched.clear()
                if time.monotonic() - last > 30:
                    print(
                        f"{role} worker {args.rank}: {count} new attempts", flush=True
                    )
                    last = time.monotonic()
        for conn in touched:
            conn.commit()


def phase(args, role, devices):
    processes = []
    try:
        for rank, device in enumerate(devices):
            cmd = [
                sys.executable,
                "-m",
                "fullscreen.run",
                "worker",
                "--bank",
                str(args.bank),
                "--models",
                str(args.models),
                "--out",
                str(args.out),
                "--role",
                role,
                "--rank",
                str(rank),
                "--world",
                str(len(devices)),
                "--student-batch",
                str(args.student_batch),
                "--spark-batch",
                str(args.spark_batch),
                "--memory",
                str(args.memory),
            ]
            processes.append(
                subprocess.Popen(
                    cmd,
                    env={
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": device,
                        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                        "TOKENIZERS_PARALLELISM": "false",
                    },
                )
            )
        while any(p.poll() is None for p in processes):
            if any(p.returncode not in (None, 0) for p in processes):
                raise RuntimeError(
                    f"{role} worker failed; resume with the same output directory"
                )
            time.sleep(1)
        if any(p.returncode for p in processes):
            raise RuntimeError(f"{role} worker failed")
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            p.wait()


def progress(out):
    spec = json.loads((out / "protocol.json").read_text())
    result = dict(questions=spec["limit"], target=TARGET)
    for role, n in ATTEMPTS.items():
        totals = Counter()
        completed = mixed = 0
        for path in out.glob(f"{role}-*.sqlite"):
            with closing(read_db(path)) as db:
                if not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='answers'"
                ).fetchone():
                    continue
                totals.update(
                    dict(
                        db.execute(
                            "SELECT outcome,count(*) FROM answers GROUP BY outcome"
                        )
                    )
                )
                complete, mixed_here = db.execute(
                    """SELECT count(*),coalesce(sum(c>0 AND w>0),0) FROM
                    (SELECT sum(outcome='correct') c,sum(outcome='wrong') w FROM answers GROUP BY id
                     HAVING count(*)=?)""",
                    (n,),
                ).fetchone()
                completed += complete
                mixed += mixed_here
        result[role] = dict(
            attempts=sum(totals.values()),
            outcomes=dict(totals),
            completed_questions=completed,
        )
        if role == "student":
            result["observed_mixed"] = mixed
    return result


def labels(db, uid):
    return [
        dict(trial=i, outcome=o, box=b, finish=f, tokens=t)
        for i, o, b, f, t in db.execute(
            "SELECT trial,outcome,box,finish,tokens FROM answers WHERE id=? ORDER BY trial",
            (uid,),
        )
    ]


def export(args, spec):
    (args.out / "complete.json").unlink(missing_ok=True)
    totals = defaultdict(Counter)
    selected = 0
    with ExitStack() as files:
        audit_file = files.enter_context(atomic(args.out / "questions.jsonl.gz", "wb"))
        audit = files.enter_context(
            gzip.GzipFile(filename="", fileobj=audit_file, mode="wb", mtime=0)
        )
        accepted = files.enter_context(atomic(args.out / "qualified.jsonl"))
        train = files.enter_context(atomic(args.out / "train_10000.jsonl"))
        dbs = {}
        with args.bank.open() as bank:
            for index, s in enumerate(bank):
                if index >= spec["limit"]:
                    break
                row = json.loads(s)
                shard = index % SHARDS
                for role in ATTEMPTS:
                    if (role, shard) not in dbs:
                        dbs[role, shard] = files.enter_context(
                            closing(read_db(dbpath(args.out, role, shard)))
                        )
                student = labels(dbs["student", shard], row["id"])
                teacher = (
                    dbs["spark", shard]
                    .execute(
                        "SELECT outcome,box,finish,tokens,response FROM answers WHERE id=? AND trial=0",
                        (row["id"],),
                    )
                    .fetchone()
                )
                if [a["trial"] for a in student] != list(range(8)) or teacher is None:
                    raise ValueError("Incomplete inference at " + row["id"])
                counts = Counter(a["outcome"] for a in student)
                mixed = bool(counts["correct"] and counts["wrong"])
                o, b, f, t, raw = teacher
                row.update(
                    student_correct=counts["correct"],
                    student_wrong=counts["wrong"],
                    student_unknown=counts["unknown"],
                    student_trials=student,
                    spark=dict(
                        outcome=o,
                        box=b,
                        finish=f,
                        tokens=t,
                        response=zlib.decompress(raw).decode(),
                    ),
                )
                blob = line(row)
                audit.write(blob.encode())
                if mixed:
                    accepted.write(blob)
                    selected += 1
                    if selected <= TARGET:
                        train.write(
                            line(
                                {
                                    k: row[k]
                                    for k in (
                                        "id",
                                        "problem",
                                        "answer",
                                        "lang",
                                        "source",
                                        "origin",
                                        "topic",
                                        "locator",
                                        "student_correct",
                                        "student_wrong",
                                        "student_unknown",
                                    )
                                }
                            )
                        )
                for key in ["overall", row["lang"], row["source"]]:
                    group = totals[key]
                    group["questions"] += 1
                    group["qualified"] += mixed
                    group["spark_" + o] += 1
    if totals["overall"]["questions"] != spec["limit"]:
        raise ValueError("Frozen bank row count mismatch")
    summary = dict(
        complete=True,
        target=TARGET,
        screened=spec["limit"],
        qualified=selected,
        train=min(TARGET, selected),
        shortfall=max(0, TARGET - selected),
        groups=totals,
        files={
            f: digest(args.out / f)
            for f in ("questions.jsonl.gz", "qualified.jsonl", "train_10000.jsonl")
        },
    )
    with atomic(args.out / "complete.json") as f:
        f.write(line(summary))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "status", "worker"])
    p.add_argument("--data", type=Path, default=Path("outputs/mixed-screen/data"))
    p.add_argument("--out", type=Path, default=Path("outputs/mixed-screen/full"))
    p.add_argument("--models", type=Path, default=Path("outputs/mixed-screen/models"))
    p.add_argument(
        "--bank",
        type=Path,
        help="Optional prebuilt candidates.jsonl with matching SHA256",
    )
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES"))
    p.add_argument(
        "--limit", type=int, help="Smoke-test prefix; use its own output directory"
    )
    p.add_argument("--student-tokens", type=int, default=2048)
    p.add_argument("--spark-tokens", type=int, default=2048)
    p.add_argument("--student-batch", type=int, default=64)
    p.add_argument("--spark-batch", type=int, default=8)
    p.add_argument("--memory", type=float, default=0.89)
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int)
    p.add_argument("--role", choices=ATTEMPTS)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.models = args.models.resolve()
    if args.action == "status":
        print(json.dumps(progress(args.out), ensure_ascii=False, indent=2))
        return
    if args.action == "worker":
        worker(args, json.loads((args.out / "protocol.json").read_text()))
        return
    devices = (args.gpus or "").split(",")
    if args.action == "run" and (
        not all(d.isdigit() for d in devices)
        or len(set(devices)) != len(devices)
        or len(devices) > SHARDS
    ):
        p.error("Set --gpus to allocated physical device IDs, for example 0,1")
    frozen = lock()
    args.bank = (args.bank or prepare(args.data.resolve())).resolve()
    if digest(args.bank) != frozen["bank_sha256"]:
        p.error("Candidate file differs from the published lock")
    for r in ATTEMPTS:
        inference.weights(r, args.models)
    if args.action == "prepare":
        print(f"Ready: {frozen['count']} questions and both pinned models")
        return
    limit = frozen["count"] if args.limit is None else args.limit
    if not (
        0 < limit <= frozen["count"]
        and 0 < args.memory < 1
        and min(
            args.spark_tokens, args.student_tokens, args.spark_batch, args.student_batch
        )
        > 0
    ):
        p.error("Invalid limit, output budget, memory or batch size")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = spec_for(args.bank, limit, args.student_tokens, args.spark_tokens)
        bind(args.out, spec)
        (args.out / "complete.json").unlink(missing_ok=True)
        for role in ATTEMPTS:
            phase(args, role, devices)
        print(json.dumps(export(args, spec), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
