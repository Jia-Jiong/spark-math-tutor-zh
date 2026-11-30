"""Lock screened questions and paired draft states for a paper-scale run, without a GPU."""

import argparse
from itertools import chain, groupby
from operator import itemgetter
from pathlib import Path

from spark_tutor.io import digest, rows, validate, write_rows


def check_question(original, result):
    for k in ("id", "family", "question", "answer", "solution", "split", "topic"):
        if original[k] != result[k]:
            raise ValueError(
                f"{result['id']}: registered {k} differs; check shard order and dataset version"
            )


def reviewed_pool(candidates, exclusions):
    excluded = {}
    for row in exclusions:
        key, reason = row["id"], row["reason"]
        if key in excluded or not isinstance(reason, str) or not reason.strip():
            raise ValueError("A reviewed exclusion needs a unique ID and a reason")
        excluded[key] = reason
    for q in candidates:
        if excluded.pop(q["id"], None) is None:
            yield q
    if excluded:
        raise ValueError(
            f"Exclusions reference unknown candidates: {list(excluded)[:3]}"
        )


def lock_bank(pool, screened, target=10000):
    pool_iter = iter(pool)
    seen, accepted = set(), []
    version = None
    for row in screened:
        q = next(pool_iter, None)
        if q is None:
            raise ValueError("More screened rows than registered candidates")
        check_question(q, row)
        if q["family"] in seen or q["split"] != "train" or q.get("external"):
            raise ValueError("Duplicated or held-out candidate")
        seen.add(q["family"])
        protocol = row["screen_protocol"]
        if (
            protocol["student"] != row["student_model"]
            or protocol["judge"] != row["judge_model"]
            or not protocol.get("teacher_base")
        ):
            raise ValueError("Screening role or base differs")
        sig = digest([protocol, row["screen_seed"]])
        if version is not None and sig != version:
            raise ValueError("Mixed screening protocols")
        version = sig
        attempts = row["attempts"]
        trials = row["trials"]
        if (
            row["teacher_ok"] not in (0, 1)
            or trials != (64 if row["teacher_ok"] else 0)
            or len(attempts) != trials
            or len({x["seed"] for x in attempts}) != trials
            or any(x["correct"] not in (0, 1) for x in attempts)
            or sum(x["correct"] for x in attempts) != row["hits"]
        ):
            raise ValueError("Incomplete 64-sample teacher/student screen")
        eligible = bool(trials and 1 <= row["hits"] <= 38)
        if row["qualified"] is not eligible:
            raise ValueError("Inconsistent screening decision")
        if eligible:
            accepted.append(
                {
                    **q,
                    **{
                        k: row[k]
                        for k in (
                            "teacher_ok",
                            "trials",
                            "hits",
                            "qualified",
                            "student_model",
                            "judge_model",
                            "screen_seed",
                        )
                    },
                    "screen_digest": sig,
                }
            )
            if len(accepted) == target:
                break
    if len(accepted) != target:
        raise ValueError(f"Only {len(accepted)} qualified families; {target} needed")
    # Randomize within the approved bank before drawing the shared single-run subset.
    return sorted(accepted, key=lambda q: digest([42, "run", q["family"]]))


def run_states(bank, drafts, target=2000, bank_size=10000):
    bank = list(bank)
    if len(bank) != bank_size or len({q["family"] for q in bank}) != bank_size:
        raise ValueError(
            "Use the complete registered bank, with one question per family"
        )
    selected = []
    bank_digest = digest(bank)
    for i, (family, group) in enumerate(groupby(drafts, key=itemgetter("family"))):
        if i >= len(bank) or bank[i]["family"] != family:
            raise ValueError("Missing, duplicated or out-of-order draft family")
        q = bank[i]
        valid = {}
        for row in group:
            check_question(q, row)
            if (
                q["qualified"] is not True
                or q["trials"] != 64
                or any(
                    row[k] != q[k]
                    for k in (
                        "student_model",
                        "judge_model",
                        "screen_digest",
                        "trials",
                        "hits",
                        "qualified",
                    )
                )
            ):
                raise ValueError("Draft provenance differs from the registered bank")
            if type(row["selected"]) is not bool:
                raise ValueError("Expected reviewed boolean selected flags")
            if row["selected"]:
                k = row["kind"]
                if k not in {"stuck", "progress"} or k in valid:
                    raise ValueError("Invalid or duplicate selected draft type")
                valid[k] = {
                    **row,
                    "state_id": f"{q['id']}:{k}",
                    "bank_digest": bank_digest,
                }
        if len(valid) == 2:
            selected.extend((valid["stuck"], valid["progress"]))
        if len(selected) == 2 * target:
            break
    if len(selected) != 2 * target:
        raise ValueError(
            f"Only {len(selected) // 2} complete families; {target} needed"
        )
    validate(selected, {"train"}, states=True)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("review", "bank", "run"))
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="original candidates for review, reviewed queue for bank, locked bank for run",
    )
    parser.add_argument(
        "--shards",
        type=Path,
        nargs="+",
        required=True,
        help="exclusion files (id, reason), numbered screens, or reviewed drafts in order",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = chain.from_iterable(rows(path) for path in args.shards)
    select = {"review": reviewed_pool, "bank": lock_bank, "run": run_states}[args.step]
    print(write_rows(args.out, select(rows(args.questions), results)))
