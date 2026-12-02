"""Retrospective four-attempt signal at the new 2,048-token budget."""

import argparse
from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3

from .bank import HERE, lock
from .scoring import classify

# Problems with disputed gold or ambiguous wording identified in the saved audit.
EXCLUDED = {
    "1c59be398e": "age reference time",
    "4636e81bec": "bakery start time and gold",
    "af23a2fed5": "ambiguous quarter multiplier",
    "0d2bb70fd7": "geometric progression gold",
}


def replay(run):
    samples = list(map(json.loads, (run / "sample.jsonl").read_text().splitlines()))
    strata = Counter()
    mixed = Counter()
    with closing(
        sqlite3.connect(
            (run / "outputs.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        for row in samples:
            src = row["source"]
            key = (src, "orca" if row["origin"] == "orca_math" else "other")
            strata[key] += 1
            attempts = db.execute(
                """SELECT response,reason,tokens FROM outputs JOIN generation_lengths
                USING(id,trial) WHERE id=? AND role='qwen'""",
                (row["id"],),
            ).fetchall()
            if len(attempts) != 4:
                raise ValueError(
                    "Expected four previously measured student attempts per question"
                )
            outcomes = {
                classify(
                    row["problem"],
                    row["answer"],
                    text,
                    reason if tokens <= 2048 else "length",
                )[1]
                for text, reason, tokens in attempts
            }
            if row["id"][:10] not in EXCLUDED and {"correct", "wrong"} <= outcomes:
                mixed[key] += 1
    spec = lock()
    quotas = Counter()
    with gzip.open(HERE / "rows.jsonl.gz", "rt") as f:
        for line in f:
            file, _, _, origin, _ = json.loads(line)
            meta = spec["files"][file]
            if meta["lang"] == "en":
                quotas[
                    meta["source"], "orca" if origin == "orca_math" else "other"
                ] += 1
    evidence = [
        dict(
            source=k[0], origin_group=k[1], scheduled=n, pilot=strata[k], mixed=mixed[k]
        )
        for k, n in sorted(quotas.items())
    ]
    return dict(
        english_four_attempt_projection=round(
            sum(x["scheduled"] * x["mixed"] / x["pilot"] for x in evidence)
        ),
        english_strata=evidence,
        measured_questions=len(samples),
        student_attempts=4,
        budget_replay=2048,
        estimated_chinese_yield=None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot_run", type=Path)
    print(json.dumps(replay(p.parse_args().pilot_run), indent=2))
