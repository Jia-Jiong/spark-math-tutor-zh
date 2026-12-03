"""Fetch the pinned official teacher benchmark releases into the server data disk."""

import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from fullscreen.bank import atomic

from .io import save

SPEC = json.loads(
    (
        Path(__file__).resolve().parents[1] / "config/spark/teacher_benchmarks.json"
    ).read_text()
)


def small_file(path, url, checksum, git_blob=False):
    def matches(raw):
        if git_blob:
            return (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                == checksum
            )
        return hashlib.sha256(raw).hexdigest() == checksum

    if path.is_file() and matches(path.read_bytes()):
        return
    with urlopen(url, timeout=90) as response:
        raw = response.read()
    if not matches(raw):
        raise ValueError(f"Source checksum mismatch: {path.name}")
    with atomic(path, "wb") as f:
        f.write(raw)


def checkout(root, spec):
    dest = root / "MathTutorBench"
    if not dest.exists():
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "source"
            subprocess.run(["git", "init", "-q", str(path)], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(path),
                    "fetch",
                    "--depth=1",
                    spec["repo"],
                    spec["revision"],
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(path),
                    "checkout",
                    "-q",
                    "--detach",
                    spec["revision"],
                ],
                check=True,
            )
            path.rename(dest)
    sha = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        sha != spec["revision"]
        or subprocess.run(
            ["git", "-C", str(dest), "diff", "--quiet", "HEAD", "--"], check=False
        ).returncode
    ):
        raise ValueError(f"Benchmark checkout differs from the pinned release: {dest}")
    return dest


def hub_files(spec, cache_dir):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    opts = {
        "repo_id": spec["repo"],
        "repo_type": spec["kind"],
        "revision": spec["revision"],
        "cache_dir": str(cache_dir),
    }
    for name, size in spec["files"].items():
        cached = try_to_load_from_cache(filename=name, **opts)
        if (
            isinstance(cached, str)
            and Path(cached).is_file()
            and Path(cached).stat().st_size == size
        ):
            path = Path(cached)
        else:
            path = Path(
                hf_hub_download(
                    filename=name,
                    force_download=isinstance(cached, str) and Path(cached).exists(),
                    **opts,
                )
            )
        if path.stat().st_size != size:
            raise ValueError(f"Incomplete pinned resource: {spec['repo']}/{name}")
    return path.parents[len(Path(name).parts) - 1]


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "prepare.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        mt = checkout(root, SPEC["mathtutorbench"])
        mr = SPEC["mrbench"]
        small_file(root / "mrbench-test.json", mr["url"], mr["sha256"])
        kit = SPEC["evalkit"]
        for name, sha in kit["files"].items():
            url = f"https://raw.githubusercontent.com/{kit['repo']}/{kit['revision']}/{name}"
            small_file(root / "evalkit" / name, url, sha, git_blob=True)
        assets = {
            "mathtutorbench": str(mt),
            "mrbench": str(root / "mrbench-test.json"),
            "evalkit": str(root / "evalkit"),
        }
        for key, spec in SPEC["hub"].items():
            assets[key] = str(
                hub_files(
                    spec, Path(os.getenv("BENCH_HF_CACHE", root.parent / "hf-hub"))
                )
            )
        save(root / "assets.json", {"release": SPEC, "paths": assets})
    return assets


def prepared(root):
    registry = json.loads((root / "assets.json").read_text())
    if registry["release"] != SPEC:
        raise ValueError(
            "Teacher benchmark releases changed. Run prepare on the server."
        )
    return {k: Path(v) if v else None for k, v in registry["paths"].items()}
