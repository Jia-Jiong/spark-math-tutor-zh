"""Generate the two English tutor benchmarks once, then score saved outputs."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from fullscreen.bank import digest
from src.utils.classroom_turns import visible_turn

from .bench_assets import SPEC
from .bench_tasks import (
    DIMS,
    MR_PROMPT,
    TASKS,
    history_id,
    math_items,
    mr_items,
    mr_rubrics,
    source_module,
)
from .io import ARMS, cache, encode, fingerprint, pack, save, stage, unpack

from .service import teacher_for_item

FORMAT = "spark-english-tutors-v1"
LABELS = ("Yes", "To some extent", "No")


def collect(
    out, arm, teacher_id, assets, get_teacher, workers, smoke=False, train_path=None, execution=None
):
    settings = {
        "release": SPEC,
        "interface": "chat:user",
        "temperature": 0,
        "thinking": False,
        "seed": 42,
        "mr_prompt": MR_PROMPT,
        "mr_max_tokens": 256,
        "math_max_tokens": 2048,
        "smoke": smoke,
        "execution": execution,
        "adapter_sha": digest(Path(__file__).with_name("bench_tasks.py")),
    }
    import json
    import unicodedata

    def norm(s):
        return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

    train = {}
    if train_path:
        settings["train_sha"] = digest(train_path)
        with train_path.open() as f:
            train = {
                norm(r["problem"]): r["id"]
                for r in map(json.loads, f)
                if r["problem"].strip()
            }
    header = {
        "format": FORMAT,
        "arm": arm,
        "teacher": teacher_id,
        "generation": settings,
    }
    dest = out / "export" / arm
    with cache(out / "work" / f"english-{arm}.sqlite", header) as db:

        def generate(name, items, messages, budget):
            # Load Spark in the parent thread before submitting work to executor threads.
            n = db.execute(
                "SELECT COUNT(*) FROM records WHERE stage=?", (name,)
            ).fetchone()[0]
            actor = get_teacher() if n < len(items) else None

            def reply(r):
                opts = {"stop": r["stop"]} if "stop" in r else {}
                choices, returned = teacher_for_item(actor, r["id"]).call(
                    messages(r),
                    temperature=0,
                    seed=42,
                    max_tokens=budget,
                    chat_template_kwargs={"enable_thinking": False},
                    **opts,
                )
                return {**r, "reply": choices[0], "returned_model": returned}

            return stage(db, name, items, reply, workers)

        # Publish MRBench first so API scoring can overlap MathTutorBench generation.
        examples = mr_items(assets["mrbench"])
        mr = examples[:2] if smoke else examples
        for row in mr:
            history = norm(row["history"])
            row["exact_train_matches"] = [
                uid for question, uid in train.items() if question in history
            ]
        replies = generate(
            "mrbench",
            mr,
            lambda r: [
                {"role": "system", "content": MR_PROMPT},
                {"role": "user", "content": r["history"]},
            ],
            256,
        )
        pack(
            dest / "mrbench.jsonl.gz",
            {
                **header,
                "scope": "mrbench",
                "count": len(mr),
                "histories": history_id(mr),
                "exact_train_overlap_positions": sum(
                    bool(r["exact_train_matches"]) for r in mr
                ),
                "rubrics": mr_rubrics(assets["evalkit"]),
            },
            replies,
        )
        math = []
        for name in TASKS:
            examples = math_items(name, assets["mathtutorbench"])
            for row in examples:
                uid = train.get(norm(row["problem"]))
                row["exact_train_matches"] = [uid] if uid is not None else []
            part = generate(
                name,
                examples[:2] if smoke else examples,
                lambda r: [{"role": "user", "content": r["prompt"]}],
                2048,
            )
            math.extend({**r, "task": name} for r in part)
        pack(
            dest / "mathtutorbench.jsonl.gz",
            {
                **header,
                "scope": "mathtutorbench",
                "count": len(math),
                "exact_train_overlap_positions": sum(
                    bool(r["exact_train_matches"]) for r in math
                ),
            },
            math,
        )


def validate(header, rows, scope):
    if (
        header["format"] != FORMAT
        or header["scope"] != scope
        or header["arm"] not in ARMS
        or header["generation"]["release"] != SPEC
        or header["count"] != len(rows)
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError(f"Unexpected {scope} bundle")
    smoke = header["generation"]["smoke"]
    if scope == "mrbench":
        if (
            len(rows) != (2 if smoke else SPEC["mrbench"]["count"])
            or history_id(rows) != header["histories"]
            or set(header["rubrics"]) != set(DIMS)
        ):
            raise ValueError("MRBench histories or rubric set changed")
    elif Counter(r["task"] for r in rows) != {
        name: 2 if smoke else count for name, count in TASKS.items()
    }:
        raise ValueError("Incomplete MathTutorBench tasks")


def score_math(bundle, out, assets):
    head, records, sha = unpack(bundle)
    validate(head, records, "mathtutorbench")
    official = source_module(
        "official_scaffolding_score",
        assets["mathtutorbench"] / "reward_model/compute_scaffolding_score.py",
    )
    formatter = object.__new__(official.PreferenceDataLoader)
    model = None

    def score(row):
        nonlocal model
        if model is None:
            model = official.RewardModel(str(assets["ped_rm"]))
        return float(model.get_scores([row["messages"]])[0])

    score_settings = {
        "model": SPEC["hub"]["ped_rm"],
        "implementation": SPEC["mathtutorbench"]["revision"],
    }
    # Scores depend only on the exact conversation and scorer. Share identical references across arms and tasks.
    requests, pairs = {}, []
    for r in records:
        keys = []
        for text in (visible_turn(r["reply"]["text"]).strip(), r["ground_truth_response"]["text"]):
            msgs = formatter._format_conversation(r, text)
            key = fingerprint(msgs)
            requests[key] = {"id": key, "messages": msgs}
            keys.append(key)
        pairs.append(keys)
    with cache(out / "work" / "mathtutorbench-rewards.sqlite", score_settings) as db:
        results = stage(db, "score", list(requests.values()), score, 1)
    scores = dict(zip(requests, results, strict=True))
    scored, metrics = [], {}
    for r, (a, b) in zip(records, pairs, strict=True):
        scored.append(
            {
                "id": r["id"],
                "task": r["task"],
                "spark_score": scores[a],
                "reference_score": scores[b],
                "win": scores[a] > scores[b],
            }
        )
    for task in TASKS:
        subset = [r for r in scored if r["task"] == task]
        metrics[task] = {
            "count": len(subset),
            "wins": sum(r["win"] for r in subset),
            "win_rate": mean(r["win"] for r in subset),
            "mean_margin": mean(
                r["spark_score"] - r["reference_score"] for r in subset
            ),
        }
    info = {**head, "source_sha": sha, "scorer": score_settings}
    dest = out / "export" / head["arm"]
    pack(dest / "mathtutorbench.scores.jsonl.gz", info, scored)
    save(dest / "mathtutorbench.report.json", {**info, "tasks": metrics})


def grade_mr(header, rows, sha, out, backend, actor, model_id, workers):
    from .judge import decision

    validate(header, rows, "mrbench")
    instruction = (
        "Evaluate only the candidate tutor reply in light of the conversation. Apply the supplied dimension "
        "and label definitions. Return JSON with label (exactly Yes, To some extent, or No) and evidence citing the text."
    )
    prompts = {d: instruction + "\n" + encode(header["rubrics"][d]) for d in DIMS}
    settings = {
        "backend": backend,
        "model": model_id,
        "endpoint": actor.url if backend == "deepseek" else "local vLLM",
        "rubrics": prompts,
        "temperature": 0,
        "max_tokens": 512,
        "histories": header["histories"],
        "visible_turns": digest(Path(__file__).resolve().parents[1] / "src/utils/classroom_turns.py"),
        "generation": header["generation"],
    }
    jobs = [
        {
            "id": encode([r["id"], d]),
            "item": r["id"],
            "family": r["id"],
            "trial": 0,
            "rubric": d,
            "content": encode(
                {
                    "conversation_history": r["history"],
                    "candidate_tutor_reply": visible_turn(r["reply"]["text"]),
                }
            ),
        }
        for r in rows
        for d in DIMS
    ]
    arm = header["arm"]
    with cache(out / "work" / f"mrbench-{backend}-protocol.sqlite", settings):
        pass
    with cache(
        out / "work" / f"mrbench-{backend}-{arm}.sqlite",
        {"settings": settings, "source_sha": sha},
    ) as db:
        votes = stage(
            db,
            "blind",
            jobs,
            lambda j: decision(
                actor, j, backend, prompts[j["rubric"]], {s: s for s in LABELS}
            ),
            workers,
        )
    returned = {r["returned_model"] for r in votes}
    if len(returned) != 1:
        raise ValueError("Judge model changed within the MRBench run")
    returned_model = returned.pop()
    with cache(
        out / "work" / f"mrbench-{backend}-identity.sqlite",
        {"settings": settings, "returned": returned_model},
    ):
        pass
    dim_counts = defaultdict(Counter)
    for v in votes:
        dim_counts[v["rubric"]][v["label"]] += 1
    metrics = {
        d: {
            "count": sum(counts.values()),
            "yes_pct": 100 * counts["Yes"] / sum(counts.values()),
            "labels": {k: counts[k] for k in LABELS},
        }
        for d, counts in dim_counts.items()
    }
    info = {
        **header,
        "source_sha": sha,
        "settings": settings,
        "returned_model": returned_model,
    }
    dest = out / "export" / arm
    pack(dest / f"mrbench.{backend}.verdicts.jsonl.gz", info, votes)
    save(dest / f"mrbench.{backend}.report.json", {**info, "dimensions": metrics})


def report_arm(folder, teacher, identities):
    """Attach comparable official reward scores and the two independent MRBench ratings."""
    import json

    combined = {}
    for scope in ("mathtutorbench", "mrbench"):
        header, records, sha = unpack(folder / (scope + ".jsonl.gz"))
        validate(header, records, scope)
        if (
            header["generation"]["smoke"]
            or header["arm"] != folder.name
            or header["teacher"] != teacher
        ):
            raise ValueError(f"Wrong checkpoint or smoke output in {folder}/{scope}")
        fixed = header["generation"]
        if identities.setdefault("english-generation", fixed) != fixed:
            raise ValueError("English test settings differ across arms")
        if scope == "mathtutorbench":
            report = json.loads((folder / "mathtutorbench.report.json").read_text())
            if (
                report["source_sha"] != sha
                or report["scorer"]["model"] != SPEC["hub"]["ped_rm"]
            ):
                raise ValueError(
                    "MathTutorBench scores belong to a different export or reward model"
                )
            combined[scope] = {
                "tasks": report["tasks"],
                "exact_train_overlap_positions": header[
                    "exact_train_overlap_positions"
                ],
            }
            continue
        combined[scope] = {
            "exact_train_overlap_positions": header["exact_train_overlap_positions"]
        }
        labels = {}
        for backend in ("glm", "deepseek"):
            stem = f"mrbench.{backend}"
            info, votes, _ = unpack(folder / (stem + ".verdicts.jsonl.gz"))
            report = json.loads((folder / (stem + ".report.json")).read_text())
            if (
                report["source_sha"] != sha
                or any(
                    report[k] != info[k]
                    for k in ("source_sha", "settings", "returned_model")
                )
                or info["settings"]["backend"] != backend
            ):
                raise ValueError(
                    "MRBench judge reports use different responses or judges"
                )
            ident = [info["settings"], info["returned_model"]]
            if identities.setdefault(stem, ident) != ident:
                raise ValueError(f"MRBench {backend} settings differ across arms")
            labels[backend] = {(v["item"], v["rubric"]): v["label"] for v in votes}
            expected = {(r["id"], d) for r in records for d in DIMS}
            if set(labels[backend]) != expected or len(votes) != len(expected):
                raise ValueError("Incomplete paired MRBench verdicts")
            combined[scope][backend] = report["dimensions"]
        combined[scope]["agreement_pct"] = {
            d: 100
            * mean(
                labels["glm"][r["id"], d] == labels["deepseek"][r["id"], d]
                for r in records
            )
            for d in DIMS
        }
    return combined
