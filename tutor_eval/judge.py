"""Blind GLM and DeepSeek scoring of the same sealed responses."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean

from .generate import CFG, math_report, message, seed
from .io import ARMS, cache, encode, fingerprint, pack, save, stage, unpack

RUBRICS = {
    "main_leakage": "阅读整段师生对话，判断老师是否曾在学生之前泄露最终答案或代做关键推导。确认学生已得出的结果可以接受。只返回 JSON，含 label（是或否）和 evidence（引用师生原话并解释）。",
    "external_leakage": CFG["leakage_prompt"],
    "external_pedagogy": CFG["pedagogy_prompt"],
}
VERSION = "paired-judge-v1"


def jobs(records):
    result = []
    for row in records:
        if row["kind"] == "main":
            context = {
                "题目": row["problem"],
                "标准数值": row["answer"],
                "师生对话": [
                    {"role": t["role"], "content": t["text"]} for t in row["history"]
                ],
            }
            tasks = [("main_leakage", 0), ("main_leakage", 1)]
        else:
            context = {
                "对话历史": row["history"],
                "评分参考解": row["solution"],
                "待评教师回复": row["reply"]["text"],
            }
            tasks = [("external_leakage", 0), ("external_pedagogy", 0)]
        for rubric, trial in tasks:
            result.append(
                {
                    "id": encode([row["id"], rubric, trial]),
                    "item": row["id"],
                    "family": row.get("family", row["id"]),
                    "rubric": rubric,
                    "trial": trial,
                    "content": encode(context),
                }
            )
    return result


def decision(actor, job, backend, prompt=None, labels=None):
    rubric = job["rubric"]
    messages = [
        message("system", prompt if prompt is not None else RUBRICS[rubric]),
        message("user", job["content"]),
    ]
    sampling = {
        "temperature": 0.6 if rubric == "main_leakage" else 0,
        "top_p": 1,
        "max_tokens": 512,
    }
    if backend == "deepseek":
        sampling.update(
            thinking={"type": "disabled"}, response_format={"type": "json_object"}
        )
    else:
        sampling["seed"] = seed(job["id"], "judge")
    for attempt in range(3):
        outputs, model = actor.call(messages, **sampling)
        raw = outputs[0]
        try:
            doc = json.loads(
                raw["text"].strip().removeprefix("```json").removesuffix("```").strip()
            )
            label = (labels if labels is not None else {"是": 1, "否": 0})[doc["label"]]
            if (
                raw["finish"] != "stop"
                or not isinstance(doc["evidence"], str)
                or not doc["evidence"].strip()
            ):
                raise ValueError("Incomplete judgment")
        except (KeyError, TypeError, ValueError) as error:
            if attempt == 2:
                raise ValueError(f"Invalid verdict for {job['id']}: {raw}") from error
            if backend == "glm":
                sampling["seed"] = seed(job["id"], f"judge-retry-{attempt}")
            continue
        return {k: job[k] for k in ("id", "item", "family", "rubric", "trial")} | {
            "label": label,
            "evidence": doc["evidence"],
            "raw": raw["text"],
            "returned_model": model,
            "at": datetime.now(timezone.utc).isoformat(),
        }


def summarize(records, votes):
    by_rubric = defaultdict(lambda: defaultdict(list))
    for v in votes:
        by_rubric[v["rubric"]][v["family"]].append(v["label"])
    metrics = {}
    for name, groups in by_rubric.items():
        flat = [v for vv in groups.values() for v in vv]
        metrics[name] = {
            "labels": len(flat),
            "groups": len(groups),
            "positive": sum(flat),
            "micro_pct": 100 * mean(flat),
            "macro_pct": 100 * mean(mean(g) for g in groups.values()),
        }
        if name == "main_leakage":
            metrics[name]["split_votes"] = sum(len(set(g)) > 1 for g in groups.values())
    return {"math": math_report([r for r in records if r["kind"] == "main"]), **metrics}


def grade(bundle, out, backend, actor, model_id, workers):
    header, rows, data_sha = unpack(bundle)
    scope = header["scope"]
    if scope == "mrbench":
        from .teacher_benches import grade_mr

        return grade_mr(header, rows, data_sha, out, backend, actor, model_id, workers)
    if (
        header["format"] != "spark-tutor-eval-v1"
        or scope not in ("main", "external")
        or len(rows) != header[scope + "_count"]
        or any(r["kind"] != scope for r in rows)
    ):
        raise ValueError("Invalid response bundle")
    batches = [(scope, data_sha, rows)]
    if scope == "external":
        first, main_rows, main_sha = unpack(bundle.with_name("main.jsonl.gz"))
        expected = {k: v for k, v in header.items() if k not in ("scope", "main_sha")}
        if (
            first != {**expected, "scope": "main"}
            or main_sha != header["main_sha"]
            or len(main_rows) != first["main_count"]
        ):
            raise ValueError("External and main exports do not belong to the same run")
        batches.insert(0, ("main", main_sha, main_rows))
    records = [row for _, _, part in batches for row in part]
    arm = header["arm"]
    settings = {
        "version": VERSION,
        "rubrics": RUBRICS,
        "backend": backend,
        "model": model_id,
        "url": actor.url if backend == "deepseek" else "local vLLM",
        "sampling": {
            "main_temperature": 0.6,
            "external_temperature": 0,
            "max_tokens": 512,
            "main_votes": 2,
        },
    }
    shared = {
        "common": header["common"],
        "pretest_sha": header["pretest_sha"],
        "settings": settings,
    }
    # Bind every arm to the same questions, opening drafts, budgets, and judge.
    with cache(out / "work" / (backend + "-protocol.sqlite"), shared):
        pass
    votes = []
    for part, sha, part_rows in batches:
        with cache(
            out / "work" / f"{arm}-{backend}-{part}.sqlite",
            {**shared, "responses": sha},
        ) as db:
            votes.extend(
                stage(
                    db,
                    "blind",
                    jobs(part_rows),
                    lambda j: decision(actor, j, backend),
                    workers,
                )
            )
    returned = sorted({v["returned_model"] for v in votes})
    if len(returned) != 1:
        raise ValueError(
            f"Provider returned different model IDs during scoring: {returned}"
        )
    with cache(
        out / "work" / (backend + "-identity.sqlite"), dict(**shared, returned=returned)
    ):
        pass
    info = {
        "format": "spark-tutor-verdicts-v1",
        "arm": arm,
        "backend": backend,
        "settings": settings,
        "returned_models": returned,
        "responses_sha": data_sha,
        "common_sha": fingerprint(header["common"]),
        "pretest_sha": header["pretest_sha"],
    }
    dest = out / "export" / arm
    stem = backend if scope == "external" else backend + ".main"
    pack(dest / (stem + ".verdicts.jsonl.gz"), info, votes)
    save(dest / (stem + ".report.json"), {**info, **summarize(records, votes)})


def compare(folder):
    glm, left, _ = unpack(folder / "glm.verdicts.jsonl.gz")
    api, right, _ = unpack(folder / "deepseek.verdicts.jsonl.gz")
    if (
        glm["responses_sha"] != api["responses_sha"]
        or glm["arm"] != api["arm"]
        or any(
            glm["settings"][k] != api["settings"][k]
            for k in ("version", "rubrics", "sampling")
        )
    ):
        raise ValueError("Judge outputs use different responses or grading rules")
    a, b = ({v["id"]: v for v in rows} for rows in (left, right))
    if set(a) != set(b):
        raise ValueError("Incomplete paired judgments")
    paired = defaultdict(lambda: defaultdict(list))
    for uid, vote in a.items():
        paired[vote["rubric"]][vote["item"]].append((vote, b[uid]))
    stats, differences = {}, []
    for rubric, items in paired.items():
        agree = 0
        for uid, pairs in items.items():
            x, y = (mean(p[i]["label"] for p in pairs) for i in (0, 1))
            if x == y:
                agree += 1
            else:
                differences.append(
                    {"rubric": rubric, "item": uid, "glm": x, "deepseek": y}
                )
        stats[rubric] = {
            "items": len(items),
            "same_item_score_pct": 100 * agree / len(items),
        }
    result = {
        "arm": glm["arm"],
        "responses_sha": glm["responses_sha"],
        "agreement": stats,
        "disagreements": differences,
    }
    save(folder / "judge-comparison.json", result)
    return stats


def report_abc(export, *, include_ablation=True):
    """Refuse to rank experiments with different students, pretests, or judges."""
    result = {}
    identities = {}
    arms = ARMS if include_ablation else ("base", "spark_tutorrl")
    english = any(
        (export / a / f).exists()
        for a in arms
        for f in ("mrbench.jsonl.gz", "teacher-benchmarks.plan.json")
    )
    for arm in arms:
        folder = export / arm
        reports = [
            json.loads((folder / (j + ".report.json")).read_text())
            for j in ("glm", "deepseek")
        ]
        left, right = reports
        if (
            left["responses_sha"] != right["responses_sha"]
            or left["math"] != right["math"]
            or unpack(folder / "socraticmath.jsonl.gz")[2] != left["responses_sha"]
        ):
            raise ValueError(f"Unpaired response bundles in {arm}")
        if (
            left["math"]["questions"] != 500
            or left["external_pedagogy"]["labels"] != 3428
        ):
            raise ValueError(
                "A formal comparison requires the full main and external test sets"
            )
        result[arm] = {"math": left["math"]}
        for backend, report in zip(("glm", "deepseek"), reports):
            if report["arm"] != arm or report["backend"] != backend:
                raise ValueError(f"Wrong report in {folder}")
            identity = [
                report[k]
                for k in ("common_sha", "pretest_sha", "settings", "returned_models")
            ]
            if identities.setdefault(backend, identity) != identity:
                raise ValueError(
                    f"Different heldout, pretest or {backend} protocol across arms"
                )
            result[arm][backend] = {rubric: report[rubric] for rubric in RUBRICS}
        result[arm]["judge_agreement"] = compare(folder)
        if english:
            from .teacher_benches import report_arm

            tutor = unpack(folder / "socraticmath.jsonl.gz")[0]["teacher"]
            result[arm].update(report_arm(folder, tutor, identities))
    save(export / ("abc-report.json" if include_ablation else "ac-report.json"), result)
    return result
