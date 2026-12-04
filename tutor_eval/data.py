"""Validate the actual student-selected train/test export before training or testing."""

import json
import unicodedata
from pathlib import Path

from fullscreen.bank import digest, lock
from fullscreen.inference import model_spec
from spark_tutor.io import rows

SOCRATIC_SHA = "1dc13838a72e11ba83fcdfbf660b596e9d014d1e2dd0c3d3d57941ed456a9995"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTERNAL = (
    ROOT.parent / "datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl"
)


def split(folder):
    manifest = json.loads((folder / "complete.json").read_text())
    metadata = json.loads((folder / "protocol.json").read_text())
    train_count = manifest["train"]
    if (
        not manifest["complete"]
        or manifest.get("target") != 10500
        or manifest["test"] != 500
        or not 1 <= train_count <= 10000
        or manifest.get("shortfall", 0) != 10000 - train_count
    ):
        raise ValueError(
            "Expected a completed student-selected split with 500 held-out questions"
        )
    if (
        metadata["bank"] != lock()["bank_sha256"]
        or metadata["samples"]["student"] != 8
        or metadata["revisions"]["student"] != model_spec("student")["revision"]
    ):
        raise ValueError("Unexpected question bank or screening student")
    seen_ids, seen_text = set(), set()
    for name, count in [("train_10000.jsonl", train_count), ("test_500.jsonl", 500)]:
        path = folder / name
        if digest(path) != manifest["files"][name]:
            raise ValueError(f"Split checksum mismatch in {name}")
        part = list(rows(path))
        if len(part) != count:
            raise ValueError(f"Wrong item count in {name}")
        for row in part:
            if row.get("lang") not in ("en", "zh"):
                raise ValueError(f"Missing or unsupported question language: {row['id']}")
            text = " ".join(unicodedata.normalize("NFC", row["problem"]).split())
            if row["id"] in seen_ids or text in seen_text:
                raise ValueError(f"Duplicate question in train/test: {row['id']}")
            counts = [row[f"student_{k}"] for k in ("correct", "wrong", "unknown")]
            if min(counts[:2]) < 1 or min(counts) < 0 or sum(counts) != 8:
                raise ValueError(f"Ineligible question: {row['id']}")
            seen_ids.add(row["id"])
            seen_text.add(text)
    return part, manifest["files"]["test_500.jsonl"]


def external(path):
    if digest(path) != SOCRATIC_SHA:
        raise ValueError(f"Expected the registered SocraticMATH export: {path}")
    part = list(rows(path))
    if (
        len({r["id"] for r in part}) != 3428
        or len(part) != 3428
        or len({r["family"] for r in part}) != 683
    ):
        raise ValueError("Unexpected SocraticMATH histories")
    # This checksum identifies the published Chinese conversation histories, including
    # items whose standalone question consists entirely of mathematical notation.
    return [dict(row, lang="zh") for row in part]
