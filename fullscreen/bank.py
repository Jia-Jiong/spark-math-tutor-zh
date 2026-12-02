"""Materialize the frozen training questions from pinned public source files."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_id(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


@contextmanager
def atomic(path, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode, dir=path.parent, delete=False) as f:
        name = Path(f.name)
        try:
            yield f
            f.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def lock():
    return json.loads((HERE / "sources.json").read_text())


def acquire(spec, cache):
    path = cache / spec["name"]
    if not path.exists():
        url = spec["url"]
        if url.startswith("https://huggingface.co/"):
            url = (
                os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
                + url[len("https://huggingface.co") :]
            )
        with atomic(path, "wb") as f:
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "20",
                    "-H",
                    "Accept: application/vnd.github.raw+json",
                    url,
                ],
                stdout=f,
                check=True,
            )
            f.flush()
            if digest(Path(f.name)) != spec["sha256"]:
                raise ValueError("Downloaded file checksum mismatch: " + spec["name"])
    if digest(path) != spec["sha256"]:
        raise ValueError("Cached file checksum mismatch: " + str(path))
    return path


def texts(path, spec):
    column = spec["column"]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(
            columns=[column], batch_size=2048
        ):
            yield from batch.column(0).to_pylist()
        return
    with path.open(encoding="utf-8-sig") as f:
        if spec["format"] == "array":
            for row in json.load(f):
                yield row[column]
        elif spec["format"] == "seven_lines":
            for first in f:
                if first.strip():
                    yield json.loads(first + "".join(islice(f, 6)))[column]
        else:
            for s in f:
                yield json.loads(s)[column]


def prepare(root):
    spec = lock()
    recipe = HERE / "rows.jsonl.gz"
    out = root / "candidates.jsonl"
    if digest(recipe) != spec["recipe_sha256"]:
        raise ValueError("Frozen row index differs from sources.json")
    if out.exists() and digest(out) == spec["bank_sha256"]:
        return out
    with gzip.open(recipe, "rt") as f:
        entries = [json.loads(s) for s in f]
    requests = {}
    for i, (file, pos, answer, origin, topic) in enumerate(entries):
        refs = requests.setdefault(file, {})
        if pos in refs:
            raise ValueError(f"Duplicate source row: {file}/{pos}")
        refs[pos] = i
    ordered = [None] * len(entries)
    for file, positions in requests.items():
        source = spec["files"][file]
        path = acquire(source, root / "raw")
        for pos, text in enumerate(texts(path, source)):
            if pos not in positions:
                continue
            i = positions[pos]
            _, _, answer, origin, topic = entries[i]
            text = text.strip()
            uid = stable_id(text)
            ordered[i] = dict(
                id=uid,
                problem=text,
                answer=answer,
                lang=source["lang"],
                source=source["source"],
                origin=origin,
                topic=topic,
                locator=f"{source['name']}:{pos}",
            )
    if None in ordered or len(ordered) != spec["count"]:
        raise ValueError("Missing frozen source rows")
    if len({r["id"] for r in ordered}) != len(ordered):
        raise ValueError("Duplicate question content")
    ordered.sort(key=lambda r: stable_id("full-bilingual-eight-01:" + r["id"]))
    with atomic(out) as f:
        for row in ordered:
            f.write(line(row))
        f.flush()
        if digest(Path(f.name)) != spec["bank_sha256"]:
            raise ValueError("Reconstructed bank checksum mismatch")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(prepare(parser.parse_args().data), flush=True)
