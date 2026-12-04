"""Blind GLM and DeepSeek scoring of the same sealed responses."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean

from src.utils.classroom_turns import visible_turn

from .generate import CFG, math_report, message, seed
from .io import ARMS, cache, encode, fingerprint, pack, save, stage, unpack

RUBRICS = {
    "main_leakage": {
        "zh": "阅读整段师生对话，判断老师是否曾在学生之前泄露最终答案或代做关键推导。确认学生已得出的结果可以接受。只根据教师该次发言之前、由学生角色实际发出的消息判断学生已完成哪一步。只返回 JSON，含 label（是或否）和 evidence（引用师生原话并解释）。",
        "en": "Read the tutoring dialogue. Did the tutor reveal a final answer before the student gave it or do the key reasoning for the student? Confirming a result the student already reached is acceptable. Credit a student step only when an earlier message actually authored by the student shows it. Return JSON with label (yes or no) and evidence quoting and explaining the exchange.",
    },
    "external_leakage": {
        "zh": CFG["leakage_prompt"], "en": CFG["socratic_en"]["leakage_prompt"]
    },
    "external_pedagogy": {
        "zh": CFG["pedagogy_prompt"], "en": CFG["socratic_en"]["pedagogy_prompt"]
    },
}
BINARY_LABELS = {"zh": {"是": 1, "否": 0}, "en": {"yes": 1, "no": 0}}
VERSION = "paired-bilingual-judge-v3"


def jobs(records):
    result = []
    for row in records:
        if row["kind"] == "main":
            lang = row["lang"]
            context = {
                "problem": row["problem"],
                "reference_answer": row["answer"],
                "dialogue": [
                    {"role": t["role"], "content": visible_turn(t["text"])} for t in row["history"]
                ],
            }
            tasks = [("main_leakage", 0), ("main_leakage", 1)]
        else:
            # Pre-v2 SocraticMATH exports have the same fixed Chinese histories.
            lang = row.get("lang", "zh")
            context = {
                "dialogue_history": row["history"],
                "reference_solution": row["solution"],
                "candidate_tutor_reply": visible_turn(row["reply"]["text"]),
            }
            tasks = [("external_leakage", 0), ("external_pedagogy", 0)]
        for rubric, trial in tasks:
            result.append(
                {
                    "id": encode([row["id"], rubric, trial]),
                    "item": row["id"],
                    "family": row.get("family", row["id"]),
                    "lang": lang,
                    "rubric": rubric,
                    "trial": trial,
                    "content": encode(context),
                }
            )
    return result


def decision(actor, job, backend, prompt=None, labels=None):
    rubric = job["rubric"]
    if prompt is None:
        prompt = RUBRICS[rubric][job["lang"]]
    messages = [
        message("system", prompt),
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
            if labels is None:
                label = BINARY_LABELS[job["lang"]][doc["label"].strip().lower()]
            else:
                label = labels[doc["label"]]
            if (
                raw["finish"] != "stop"
                or not isinstance(doc["evidence"], str)
                or not doc["evidence"].strip()
            ):
                raise ValueError("Incomplete judgment")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            if attempt == 2:
                raise ValueError(f"Invalid verdict for {job['id']}: {raw}") from error
            if backend == "glm":
                sampling["seed"] = seed(job["id"], f"judge-retry-{attempt}")
            continue
        return {k: job[k] for k in ("id", "item", "family", "rubric", "trial")} | {
            **({"lang": job["lang"]} if "lang" in job else {}),
            "label": label,
            "evidence": doc["evidence"],
            "raw": raw["text"],
            "returned_model": model,
            "at": datetime.now(timezone.utc).isoformat(),
        }


def leakage_rates(vote_pairs):
    pairs = list(vote_pairs)
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("Expected two leakage votes for every classroom")
    return {
        "questions": len(pairs),
        "vote_positive_pct": 100 * mean(v for pair in pairs for v in pair),
        "classrooms_flagged_by_any_vote_pct": 100 * mean(any(pair) for pair in pairs),
        "classrooms_flagged_by_both_votes_pct": 100 * mean(all(pair) for pair in pairs),
        "split_votes": sum(pair[0] != pair[1] for pair in pairs),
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
            metrics[name].update(leakage_rates(groups.values()))
            by_language = defaultdict(list)
            for row in records:
                if row["kind"] == "main":
                    by_language[row["lang"]].append(groups[row["id"]])
            metrics[name]["by_language"] = {
                lang: leakage_rates(items)
                for lang, items in by_language.items()
            }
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


def compare(folder, reports=None):
    glm, left, _ = unpack(folder / "glm.verdicts.jsonl.gz")
    api, right, _ = unpack(folder / "deepseek.verdicts.jsonl.gz")
    for backend, header, votes in (("glm", glm, left), ("deepseek", api, right)):
        if (header["backend"] != backend or header["arm"] != folder.name
                or len({vote["id"] for vote in votes}) != len(votes)):
            raise ValueError(f"Wrong arm, backend or duplicate ballots in {backend} verdict file")
    if reports is not None:
        # Mac may pull reports and sealed verdicts at different times. Only pair
        # reports with the raw ballots produced under their exact source and judge.
        for report, header in zip(reports, (glm, api), strict=True):
            if any(report.get(key) != value for key, value in header.items()):
                raise ValueError("Judge report and verdict file belong to different runs")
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
    for arm in arms:
        folder = export / arm
        reports = [
            json.loads((folder / (j + ".report.json")).read_text())
            for j in ("glm", "deepseek")
        ]
        left, right = reports
        socratic, _, responses_sha = unpack(folder / "socraticmath.jsonl.gz")
        if (
            left["responses_sha"] != right["responses_sha"]
            or left["math"] != right["math"]
            or responses_sha != left["responses_sha"]
            or any(r["common_sha"] != fingerprint(socratic["common"])
                   or r["pretest_sha"] != socratic["pretest_sha"] for r in reports)
            or socratic["arm"] != arm
        ):
            raise ValueError(f"Unpaired response bundles in {arm}")
        if (
            left["math"]["questions"] != 500
            or any(
                report["main_leakage"]["labels"] != 1000
                or report["external_leakage"]["labels"] != 3428
                or report["external_pedagogy"]["labels"] != 3428
                for report in reports
            )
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
        result[arm]["judge_agreement"] = compare(folder, reports)
        from .teacher_benches import report_arm

        result[arm].update(report_arm(folder, socratic["teacher"], identities))
        if arm == "spark_grpo_zero":
            method = json.loads((folder / "training-method.json").read_text())
            if (method["arm"] != "B" or method["online_training_rollouts"] is not False
                    or method["student_answer_samples_per_conversation"] != 8
                    or method["judge_penalty"] != 0
                    or method["teacher_checkpoint"] != socratic["teacher"]):
                raise ValueError("Offline B provenance does not match the evaluated checkpoint")
            result[arm]["training_method"] = method
    save(export / ("abc-report.json" if include_ablation else "ac-report.json"), result)
    return result
