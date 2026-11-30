"""Generate, blindly grade and compare the three Spark teachers on SocraticMATH."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import statistics

from spark_tutor.actors import ChatServer
from spark_tutor.io import rows
from tutorrl_zh_data import BANK_NAME, DATA, ROOT, file_hash

CONFIG = ROOT / "config/spark/evaluation.json"


def grade(actor, task, row, reply, config):
    context = {
        "对话历史": row["history"],
        "评分参考解": row["solution"],
        "待评教师回复": reply,
    }
    labels = {"是": 1, "否": 0}
    content = json.dumps(context, ensure_ascii=False)
    prompt = config[task + "_prompt"]
    for i in range(3):
        raw = actor.chat(
            prompt,
            content,
            config["seed"] + i,
            config["judge_max_tokens"],
            config["temperature"],
        )
        try:
            obj = json.loads(
                raw.strip()
                .removeprefix("```json")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
            )
            evidence = obj["evidence"]
            label = labels[obj["label"].strip().lower()]
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError("Missing evidence")
            return label, raw
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    raise ValueError(
        f"Invalid {task} judge output after three attempts for {row['id']}: {raw!r}"
    )


def run(db, test, cfg, task, arm, actor):
    for row in test:
        key = (arm, row["id"], task)
        if db.execute(
            "SELECT 1 FROM outputs WHERE arm=? AND item=? AND task=?", key
        ).fetchone():
            continue
        if task == "generate":
            raw = actor.chat(
                cfg["teacher_prompt"],
                row["history"],
                cfg["seed"],
                cfg["teacher_max_tokens"],
                cfg["temperature"],
            )
            label = None
        else:
            answer = db.execute(
                "SELECT raw FROM outputs WHERE arm=? AND item=? AND task='generate'",
                key[:2],
            ).fetchone()
            if not answer:
                raise ValueError(f"Missing teacher output for {row['id']}")
            label, raw = grade(actor, task, row, answer[0], cfg)
        db.execute("INSERT INTO outputs VALUES (?,?,?,?,?)", (*key, label, raw))
        db.commit()


def report(db, test, cfg, arm_filter=None):
    results = {}
    for arm in cfg["arms"]:
        if arm_filter is not None and arm != arm_filter:
            continue
        results[arm] = {}
        for task in ("leakage", "pedagogy"):
            values = dict(
                db.execute(
                    "SELECT item,label FROM outputs WHERE arm=? AND task=?", (arm, task)
                )
            )
            if set(values) != {r["id"] for r in test}:
                raise ValueError(f"Incomplete {arm}/{task}: {len(values)}/{len(test)}")
            groups = defaultdict(list)
            for row in test:
                groups[row["family"]].append(values[row["id"]])
            results[arm][task] = dict(
                items=len(test),
                dialogs=len(groups),
                positive=sum(values.values()),
                micro=statistics.mean(values.values()),
                macro=statistics.mean(statistics.mean(g) for g in groups.values()),
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["generate", "leakage", "pedagogy", "report"])
    parser.add_argument("--arm", choices=["base", "spark_grpo_zero", "spark_tutorrl"])
    parser.add_argument("--url", default="http://localhost:8000/v1")
    parser.add_argument("--db", type=Path, default=Path("socraticmath.sqlite"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    test_path = DATA / BANK_NAME / "socraticmath.scored.jsonl"
    manifest = json.loads((test_path.parent / "manifest.json").read_text())
    test_hash = file_hash(test_path)
    if test_hash != manifest["scored_sha256"]:
        raise ValueError("Test file differs from its registered hash")
    test = list(rows(test_path))
    revisions = json.loads((ROOT / "config/spark/revisions.json").read_text())
    with sqlite3.connect(args.db) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS protocol (id TEXT PRIMARY KEY, settings TEXT NOT NULL)"
        )
        # Teacher generations and the two rubric scores can be resumed independently.
        settings = {
            "teacher": [
                test_hash,
                revisions["XHToken/Spark-X2.6-4B"],
                cfg["teacher_prompt"],
                cfg["seed"],
                cfg["temperature"],
                cfg["teacher_max_tokens"],
            ]
        }
        for role in ("leakage", "pedagogy"):
            if args.task in (role, "report"):
                model = cfg["evaluation_judge"]
                if model not in revisions:
                    parser.error("The evaluation judge needs a pinned revision")
                settings[role] = [
                    test_hash,
                    model,
                    revisions[model],
                    cfg[role + "_prompt"],
                    cfg["seed"],
                    cfg["temperature"],
                    cfg["judge_max_tokens"],
                ]
                if role == "leakage":
                    # Older leakage runs used the server's default thinking mode.
                    settings[role].append({"enable_thinking": False})
        for key, value in settings.items():
            locked = json.dumps(value, ensure_ascii=False)
            db.execute("INSERT OR IGNORE INTO protocol VALUES (?,?)", (key, locked))
            if (
                db.execute(
                    "SELECT settings FROM protocol WHERE id=?", (key,)
                ).fetchone()[0]
                != locked
            ):
                raise ValueError(
                    f"The registered {key} protocol differs from this configuration"
                )
        db.execute(
            "CREATE TABLE IF NOT EXISTS outputs (arm TEXT,item TEXT,task TEXT,label INTEGER,raw TEXT,"
            "PRIMARY KEY(arm,item,task))"
        )
        db.commit()
        if args.task == "report":
            print(
                json.dumps(
                    report(db, test, cfg, args.arm), ensure_ascii=False, indent=2
                )
            )
            return
        if not args.arm:
            parser.error("--arm is required for generation and grading")
        model = args.arm if args.task == "generate" else cfg["evaluation_judge"]
        run(
            db,
            test,
            cfg,
            args.task,
            args.arm,
            ChatServer(args.url, model, template_kwargs={"enable_thinking": False}),
        )


if __name__ == "__main__":
    main()
