"""Portable evaluation records. Only sealed gzip files and reports need to be copied."""

import fcntl
import gzip
import hashlib
import json
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from itertools import chain

from fullscreen.bank import atomic

ARMS = ("base", "spark_grpo_zero", "spark_tutorrl")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def save(path, obj):
    with atomic(path) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def pack(path, header, records):
    checksum = hashlib.sha256()
    count = 0
    with (
        atomic(path, "wb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as gz,
    ):
        for row in chain([header], records):
            data = (encode(row) + "\n").encode()
            checksum.update(data)
            gz.write(data)
            count += 1
        gz.write(
            (
                encode({"records": count - 1, "sha256": checksum.hexdigest()}) + "\n"
            ).encode()
        )
    return checksum.hexdigest()


def unpack(path):
    with gzip.open(path, "rb") as f:
        lines = f.readlines()
    if len(lines) < 3:
        raise ValueError(f"Incomplete export: {path}")
    footer = json.loads(lines.pop())
    if footer != {
        "records": len(lines) - 1,
        "sha256": hashlib.sha256(b"".join(lines)).hexdigest(),
    }:
        raise ValueError(f"Invalid export checksum: {path}")
    return json.loads(lines[0]), [json.loads(x) for x in lines[1:]], footer["sha256"]


@contextmanager
def cache(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.with_suffix(".lock").open("a") as guard,
        closing(sqlite3.connect(path, timeout=60)) as db,
    ):
        # Serialize owners before deciding which generated items still need a paid call.
        fcntl.flock(guard, fcntl.LOCK_EX)
        db.execute(
            "CREATE TABLE IF NOT EXISTS protocol(id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
        )
        db.execute("INSERT OR IGNORE INTO protocol VALUES(1,?)", (encode(settings),))
        if db.execute("SELECT value FROM protocol WHERE id=1").fetchone()[0] != encode(
            settings
        ):
            raise ValueError(
                f"Evaluation settings changed; choose a fresh output directory: {path}"
            )
        db.execute(
            "CREATE TABLE IF NOT EXISTS records(stage TEXT, id TEXT, data TEXT, PRIMARY KEY(stage,id))"
        )
        db.commit()
        yield db


def stage(db, name, items, produce, workers):
    """Bound in-flight work and commit completed items while slower items still run."""
    keys = [x["id"] for x in items]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate ID in {name}")
    values = {
        k: json.loads(v)
        for k, v in db.execute("SELECT id,data FROM records WHERE stage=?", (name,))
    }
    todo = iter(x for x in items if x["id"] not in values)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        while True:
            while len(pending) < workers:
                item = next(todo, None)
                if item is None:
                    break
                pending[pool.submit(produce, item)] = item["id"]
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                uid = pending.pop(future)
                value = future.result()
                db.execute(
                    "INSERT INTO records VALUES(?,?,?)", (name, uid, encode(value))
                )
                db.commit()
                values[uid] = value
                if len(values) % 100 == 0:
                    print(f"{name} {len(values)}/{len(keys)}", flush=True)
    return [values[k] for k in keys]
