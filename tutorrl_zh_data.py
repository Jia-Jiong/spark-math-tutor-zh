"""Prepare the independent Chinese tutor test and screen the Chinese TutorRL bank."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import re
import time
from itertools import zip_longest

from prepare_scale_math import file_hash
from tutorrl_zh_bank import BANK_NAME, build
from spark_tutor.data import scalar
from spark_tutor.io import rows, write_rows
from src.utils.answers import literal_match
from tutorrl_zh_fast import fast_results, monitored_results
from tutorrl_zh_screen import (
    generate_batches,
    pending_batches,
    project_remaining,
    visible_devices,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets"
PROMPT = ROOT / "prompt_templates/zh/student_attempt_prompt.txt"
STUDENT = "Qwen/Qwen3-4B-Instruct-2507"
TRAIN_SIZE = 10000
HOLDOUT_SIZE = 500


def screen_settings(source_hash, model, revision, fast=False):
    settings = [
        source_hash,
        file_hash(PROMPT),
        model,
        revision,
        64,
        0.6,
        50,
        1.0,
        3900,
        42,
    ]
    return settings + ["full64-or-48+16-reject-at-39"] if fast else settings


def publish_rows(path, records):
    if path.exists():
        if any(saved != new for saved, new in zip_longest(rows(path), records)):
            raise ValueError(
                f"Existing artifact differs: {path}. Prepare a fresh output directory."
            )
    else:
        write_rows(path, records)


def usable_contexts(contexts):
    # Some released transcripts concatenate other problems, exposing source IDs or keys.
    marker = re.compile(r"【ProblemID】|【解析】|〖解析〗|【答案】")
    flagged = {r["family"] for r in contexts if marker.search(r["history"])}
    return [r for r in contexts if r["family"] not in flagged], sorted(flagged)


def prepare(data, out):
    socratic = data / "raw/socraticmath/data"
    source = socratic / "SocratesMATH_testdata.jsonl"
    refs = {}
    with (socratic / "csv/SocratesMATH.csv").open(encoding="gb18030", newline="") as f:
        for row in csv.DictReader(f):
            first = row["对话"].strip().split("\n老师：")[0].strip()
            refs[first] = (row["题目"].strip(), row["解析"].strip())
    contexts, protected = [], set()
    for i, line in enumerate(source.open(), 1):
        history, reference = json.loads(line)
        first = history.strip().split("\n老师：")[0].strip()
        question, solution = refs[first]
        protected.add(question)
        contexts.append(
            dict(
                id=f"socraticmath:test:{i}",
                family=hashlib.sha256(first.encode()).hexdigest(),
                history=history,
                question=question,
                solution=solution,
                reference=reference,
            )
        )
    if len(contexts) != 3440 or len({r["family"] for r in contexts}) != 685:
        raise ValueError("Unexpected SocraticMATH test split")
    validation = socratic / "SocratesMATH_valdata.jsonl"
    for dialog in json.loads(validation.read_text()):
        first = "学生：" + dialog["conversations"][0]["value"].strip()
        protected.add(refs[first][0])
    selected, audit = build(data, protected)
    clean, excluded = usable_contexts(contexts)
    publish_rows(out / "candidates.jsonl", selected)
    publish_rows(out / "socraticmath.test.jsonl", contexts)
    publish_rows(out / "socraticmath.scored.jsonl", clean)
    manifest = dict(
        **audit,
        validation_source_sha256=file_hash(validation),
        test_reference_source_sha256=file_hash(socratic / "csv/SocratesMATH.csv"),
        test_source_sha256=file_hash(source),
        candidates_sha256=file_hash(out / "candidates.jsonl"),
        test_sha256=file_hash(out / "socraticmath.test.jsonl"),
        candidates=len(selected),
        by_stage=dict(Counter(x["stage"] for x in selected)),
        by_source=dict(Counter(x["source"] for x in selected)),
        by_topic=dict(Counter(x["topic"] for x in selected)),
        scored_sha256=file_hash(out / "socraticmath.scored.jsonl"),
        scored_contexts=len(clean),
        scored_dialogs=len({r["family"] for r in clean}),
        excluded_test_families=excluded,
        excluded_test_ids=[r["id"] for r in contexts if r["family"] in excluded],
        test_contexts=len(contexts),
        test_dialogs=685,
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def pilot_sample(candidates, per_group, by_source=False):
    counts = Counter()
    selected = []
    for row in candidates:
        key = (row["source"], row["stage"]) if by_source else row["stage"]
        if counts[key] < per_group:
            selected.append(row)
            counts[key] += 1
    return selected


def difficulty_summary(items, scores):
    buckets = [0] * 6
    stages, sources = {}, {}
    for r in items:
        hit = scores[r["id"]]
        category = "过难" if hit == 0 else "合格" if hit <= 38 else "过易"
        if category == "合格":
            buckets[(hit * 10 - 1) // 64] += 1
        for table, name in [(stages, r["stage"]), (sources, r["source"])]:
            counts = table.setdefault(name, Counter())
            counts["已测"] += 1
            counts[category] += 1
    return dict(by_stage=stages, by_source=sources, eligible_by_decile=buckets)


def register_splits(out, eligible, scores, settings):
    """Randomize by family with a fixed seed after screening, as a separate split step."""
    target = TRAIN_SIZE + HOLDOUT_SIZE
    if len(eligible) < target:
        raise SystemExit(
            f"Qualified {len(eligible)} / {target}. More eligible families are needed."
        )
    selected = eligible[:target]
    if len({r["family"] for r in selected}) != target:
        raise ValueError("Duplicate families across the proposed splits")
    ordered = sorted(
        selected, key=lambda r: hashlib.sha256(("42/" + r["family"]).encode()).digest()
    )
    held = {r["family"] for r in ordered[:HOLDOUT_SIZE]}
    splits = {
        "holdout": [r for r in selected if r["family"] in held],
        "train": [r for r in selected if r["family"] not in held],
    }
    result = dict(screen_settings=json.loads(settings), splits={})
    for name, items in splits.items():
        output = out / name / (name + ".jsonl")
        fields = ("id", "family", "source", "stage", "topic", "problem", "answer")
        publish_rows(
            output,
            (
                {
                    **{k: r[k] for k in fields},
                    "student_hits": scores[r["id"]],
                    "student_solve_rate": scores[r["id"]] / 64,
                }
                for r in items
            ),
        )
        result["splits"][name] = dict(
            count=len(items),
            sha256=file_hash(output),
            **difficulty_summary(items, scores),
        )
    (out / "splits.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )


def screen(
    out,
    model,
    revision,
    batch_size,
    tensor_parallel_size,
    pilot_per_stage=0,
    pilot_per_stratum=0,
    replicas=1,
    fast=False,
    gpu_memory=0.94,
    max_seqs=128,
):
    if (
        batch_size < 1
        or min(pilot_per_stage, pilot_per_stratum) < 0
        or not revision
        or (pilot_per_stage and pilot_per_stratum)
    ):
        raise ValueError(
            "Positive batch size and a pinned student revision are required"
        )
    if (
        tensor_parallel_size < 1
        or replicas < 1
        or (replicas > 1 and tensor_parallel_size != 1)
    ):
        raise ValueError(
            "Use one independently loaded student per GPU with --replicas; set tensor parallel size to 1"
        )
    if fast and (not 0 < gpu_memory < 1 or max_seqs < 1 or tensor_parallel_size != 1):
        raise ValueError(
            "Fast screening needs TP=1, positive concurrency and a GPU memory fraction between 0 and 1"
        )
    if replicas > 1:
        visible_devices(replicas)
    src = out / "candidates.jsonl"
    source_hash = file_hash(src)
    manifest = json.loads((out / "manifest.json").read_text())
    if source_hash != manifest["candidates_sha256"]:
        raise ValueError("Candidate file differs from its registered hash")
    prompt = PROMPT.read_text().strip()
    settings = json.dumps(screen_settings(source_hash, model, revision, fast))
    with (
        (out / "screen.lock").open("a") as lock,
        sqlite3.connect(out / "difficulty.sqlite") as db,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another screening coordinator is already running for this bank"
            ) from exc
        db.execute(
            "CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, settings TEXT NOT NULL)"
        )
        db.execute("INSERT OR IGNORE INTO metadata VALUES (1,?)", (settings,))
        registered = db.execute("SELECT settings FROM metadata WHERE id=1").fetchone()[
            0
        ]
        if fast and registered == json.dumps(
            screen_settings(source_hash, model, revision)
        ):
            # Every previously completed 64-answer observation is valid in fast mode.
            db.execute("UPDATE metadata SET settings=? WHERE id=1", (settings,))
        elif registered != settings:
            raise ValueError(
                "Cached protocol differs; resume a fast run with --fast and the same bank, model and prompt"
            )
        db.execute(
            "CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, hits INTEGER, attempts TEXT)"
        )
        db.commit()
        scores = dict(db.execute("SELECT id,hits FROM scores"))
        candidates = list(rows(src))
        pilot_count = pilot_per_stage or pilot_per_stratum
        scope = (
            pilot_sample(candidates, pilot_count, bool(pilot_per_stratum))
            if pilot_count
            else candidates
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS generation_tokens (id TEXT PRIMARY KEY, tokens INTEGER NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS last_speed (layout TEXT PRIMARY KEY, measured TEXT NOT NULL)"
        )
        layout_args = [replicas, tensor_parallel_size, batch_size]
        if fast:
            layout_args.extend(["fast", gpu_memory, max_seqs])
        layout = json.dumps(layout_args)
        started = time.monotonic()
        last_log = None
        count = tokens = 0
        lookup = {r["id"]: r for r in scope}
        known_eligible = sum(1 <= hits <= 38 for hits in scores.values())
        batches = pending_batches(
            scope,
            scores,
            batch_size,
            None if pilot_count else TRAIN_SIZE + HOLDOUT_SIZE,
        )
        telemetry = {}
        if fast:
            results = fast_results(
                batches,
                lookup,
                model,
                revision,
                replicas,
                prompt,
                batch_size,
                gpu_memory,
                max_seqs,
            )
            if any(r["id"] not in scores for r in scope):
                results = monitored_results(results, out, telemetry)
        else:
            results = generate_batches(
                batches, model, revision, tensor_parallel_size, replicas, prompt
            )
        generated_attempts = 0
        for result in results:
            for row_id, values, generated in result:
                hits = sum(literal_match(v, lookup[row_id]["answer"]) for v in values)
                if len(values) != 64 and not (
                    fast and len(values) == 48 and hits >= 39
                ):
                    raise RuntimeError(
                        f"Invalid number of observed student answers for {row_id}"
                    )
                generated_attempts += len(values)
                db.execute(
                    "INSERT INTO scores VALUES (?,?,?)",
                    (row_id, hits, json.dumps(values, ensure_ascii=False)),
                )
                db.execute(
                    "INSERT INTO generation_tokens VALUES (?,?)", (row_id, generated)
                )
                scores[row_id] = hits
                known_eligible += int(1 <= hits <= 38)
                count += 1
                tokens += generated
            db.commit()
            now = time.monotonic()
            if last_log is None or now - last_log >= 60:
                print(
                    f"本次新筛 {count} 题，缓存共 {len(scores)} 题，已合格 {known_eligible} 题，"
                    f"本次平均 {tokens / (now - started):.0f} 输出 tokens/s",
                    flush=True,
                )
                last_log = now
        elapsed = time.monotonic() - started
        timing = None
        if count:
            timing = dict(
                replicas=replicas,
                tensor_parallel_size=tensor_parallel_size,
                batch_size_per_replica=batch_size,
                new_questions=count,
                wall_seconds=round(elapsed, 2),
                output_tokens=tokens,
                wall_output_tokens_per_second=tokens / elapsed,
                mean_tokens_per_answer=tokens / generated_attempts,
                observed_attempts=generated_attempts,
                skipped_attempts=64 * count - generated_attempts,
                questions_per_hour=3600 * count / elapsed,
                fast=fast,
                gpu_memory_fraction=gpu_memory if fast else None,
                max_active_sequences=max_seqs if fast else 64,
                **telemetry,
            )
            db.execute(
                "INSERT OR REPLACE INTO last_speed VALUES (?,?)",
                (layout, json.dumps(timing)),
            )
            db.commit()
        else:
            previous = db.execute(
                "SELECT measured FROM last_speed WHERE layout=?", (layout,)
            ).fetchone()
            if previous:
                timing = json.loads(previous[0])
        tested = [r for r in scope if r["id"] in scores]
        stats = difficulty_summary(tested, scores)
        stats["screen_settings"] = json.loads(settings)
        stats["hits_for_early_stops"] = "observed lower bound" if fast else None
        stats["timing"] = timing
        stats["timing_from_previous_run"] = not count and timing is not None
        if pilot_per_stratum:
            tokens_by_id = dict(db.execute("SELECT id,tokens FROM generation_tokens"))
            population = Counter((r["source"], r["stage"]) for r in candidates)
            strata = {}
            for r in tested:
                key = (r["source"], r["stage"])
                cell = strata.setdefault(
                    key,
                    dict(
                        population=population[key],
                        screened=0,
                        eligible=0,
                        timed_questions=0,
                        output_tokens=0,
                    ),
                )
                if r["id"] in tokens_by_id:
                    cell["timed_questions"] += 1
                    cell["output_tokens"] += tokens_by_id[r["id"]]
                cell["screened"] += 1
                cell["eligible"] += int(1 <= scores[r["id"]] <= 38)
            stats["pilot_strata"] = [
                dict(source=k[0], stage=k[1], **v) for k, v in sorted(strata.items())
            ]
            stats["estimated_eligible_families"] = round(
                sum(
                    c["population"] * c["eligible"] / c["screened"]
                    for c in strata.values()
                )
            )
            stats["projection"] = project_remaining(
                candidates,
                scores,
                strata,
                timing["wall_output_tokens_per_second"] if timing else None,
                TRAIN_SIZE + HOLDOUT_SIZE,
            )
        answers = {r["id"]: r["answer"] for r in tested}
        formatting = Counter()
        for row_id, attempts in db.execute("SELECT id,attempts FROM scores"):
            if row_id not in answers:
                continue
            gold = answers[row_id]
            target = scalar(gold)
            values = json.loads(attempts)
            if len(values) < 64:
                formatting["easy_questions_stopped_early"] += 1
                formatting["skipped_attempts"] += 64 - len(values)
            for value in values:
                formatting["attempts"] += 1
                if value is None:
                    formatting["no_boxed_answer"] += 1
                elif (
                    len(value) <= 128
                    and not literal_match(value, gold)
                    and scalar(value) == target
                ):
                    formatting["numeric_match_but_string_mismatch"] += 1
        stats["answer_format"] = formatting
        report_path = out / (
            "pilot-report.json" if pilot_count else "screen-report.json"
        )
        pending_report = report_path.with_suffix(".tmp")
        pending_report.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
        )
        pending_report.replace(report_path)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        if pilot_count:
            return
        eligible = [r for r in tested if 1 <= scores[r["id"]] <= 38]
        register_splits(out, eligible, scores, settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "screen"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA / BANK_NAME)
    parser.add_argument("--model", default=STUDENT)
    parser.add_argument(
        "--revision",
        default=json.loads((ROOT / "config/spark/revisions.json").read_text())[STUDENT],
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Questions per GPU (default 8 for --fast, otherwise 4)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Rolling single-GPU replicas with exact easy-item rejection at 39 hits",
    )
    parser.add_argument(
        "--gpu-memory",
        type=float,
        default=0.94,
        help="Fast mode vLLM memory fraction (default 0.94)",
    )
    parser.add_argument(
        "--max-seqs",
        type=int,
        default=128,
        help="Fast mode active sequences per GPU (default 128)",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="Independent student copies; use 4 on a four-GPU host",
    )
    pilots = parser.add_mutually_exclusive_group()
    pilots.add_argument(
        "--pilot-per-stage",
        type=int,
        default=0,
        help="Screen this many per stage and report difficulty without exporting a train set",
    )
    pilots.add_argument(
        "--pilot-per-stratum",
        type=int,
        default=0,
        help="Screen up to this many per source and stage before a full run",
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.out)
    else:
        screen(
            args.out,
            args.model,
            args.revision,
            args.batch_size if args.batch_size is not None else (8 if args.fast else 4),
            args.tensor_parallel_size,
            args.pilot_per_stage,
            args.pilot_per_stratum,
            args.replicas,
            args.fast,
            args.gpu_memory,
            args.max_seqs,
        )
