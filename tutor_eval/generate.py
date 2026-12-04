"""Collect shared pretests, live tutoring and fixed-history turns without a judge."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from fullscreen.bank import digest
from fullscreen.inference import INSTRUCTIONS, model_spec
from fullscreen.scoring import classify
from src.utils.classroom_turns import teacher_closed, visible_turn

from .data import ROOT, SOCRATIC_SHA
from .io import cache, encode, fingerprint, pack, save, stage
from .service import teacher_for_item

COPIES = 8
TURNS = 16
TUTOR = {
    "en": "Guide this math student in English. Address their current reasoning with a short hint or question. Avoid giving away the answer. End with <end_of_conversation> when finished.",
    "zh": "你是数学老师。请用中文，根据学生当前的思路，用简短的提示或问题引导学生，避免提前公布答案。自然结束时输出 <end_of_conversation>。",
}
STUDENT = {
    "en": "You are a math student. Respond briefly in English to the teacher's latest hint and try the next step yourself.",
    "zh": "你是数学学生。请用中文简短回应老师刚才的提示，自己尝试下一步。",
}
CONTEXT = {
    "zh": "你已结束下面的辅导。参考这段对话，自己完成原题。",
    "en": "Tutoring has ended. Use the discussion below and solve the original problem yourself.",
}
SOLVE_PROMPT = {
    "en": INSTRUCTIONS["en"] + " Write in English.",
    "zh": INSTRUCTIONS["zh"] + " 请用中文作答。",
}
CFG = json.loads((ROOT / "config/spark/evaluation.json").read_text())


def protocol(test_sha):
    return {
        "version": 3,
        "main_sha": test_sha,
        "external_sha": SOCRATIC_SHA,
        "student": model_spec("student")["repo"],
        "student_revision": model_spec("student")["revision"],
        "base_teacher_revision": model_spec("spark")["revision"],
        "attempts": COPIES,
        "utterance_limit": TURNS,
        "generation_code": digest(Path(__file__)),
        "inference_client": digest(Path(__file__).with_name("service.py")),
        "scoring_code": {
            p.name: digest(p)
            for p in [
                ROOT / "fullscreen/scoring.py",
                ROOT / "spark_tutor/data.py",
                ROOT / "src/utils/answers.py",
                ROOT / "src/utils/classroom_turns.py",
            ]
        },
        "independent_prompts": SOLVE_PROMPT,
        "external_prompt": {
            "zh": CFG["teacher_prompt"], "en": CFG["socratic_en"]["teacher_prompt"]
        },
        "external_tokens": CFG["teacher_max_tokens"],
        "external_temperature": CFG["temperature"],
        "external_seed": CFG["seed"],
    }


def seed(uid, phase):
    return int(
        hashlib.sha256(f"heldout-v1:{uid}:{phase}".encode()).hexdigest()[:8], 16
    ) % (2**31 - 1)


def message(role, content):
    return {"role": role, "content": content}


def sample(actor, messages, uid, phase, tokens, temperature, n=1):
    outputs, _ = actor.call(
        messages,
        seed=seed(uid, phase),
        n=n,
        temperature=temperature,
        top_p=1,
        top_k=50,
        max_tokens=tokens,
        chat_template_kwargs={"enable_thinking": False},
    )
    return outputs


def solve(actor, row, history=None):
    lang, q = row["lang"], row["problem"]
    user = q
    if history is not None:
        user = (
            CONTEXT[lang]
            + "\n"
            + encode([{"role": t["role"], "text": visible_turn(t["text"])} for t in history])
            + "\n\n"
            + q
        )
    messages = [message("system", SOLVE_PROMPT[lang]), message("user", user)]
    answers = sample(
        actor,
        messages,
        row["id"],
        "before" if history is None else "after",
        2048,
        0.6,
        COPIES,
    )
    for answer in answers:
        answer["box"], answer["outcome"] = classify(
            q, row["answer"], visible_turn(answer["text"]), answer["finish"]
        )
    return answers


def dialogue(teacher, student, row, before):
    lang, uid = row["lang"], row["id"]
    teacher = teacher_for_item(teacher, uid)
    draft = before[0]  # Chosen by index before correctness is known.
    hist = [{"role": "student", "text": draft["text"], "finish": draft["finish"]}]
    while len(hist) < TURNS:
        teaching = hist[-1]["role"] == "student"
        role = "teacher" if teaching else "student"
        intro = (TUTOR if teaching else STUDENT)[lang] + "\n" + row["problem"]
        messages = [message("system", intro)]
        # Use a student-facing user opening so both chat templates alternate correctly.
        if not teaching:
            messages.append(message("user", row["problem"]))
        messages += [
            message("assistant" if t["role"] == role else "user", visible_turn(t["text"]))
            for t in hist
        ]
        reply = sample(
            teacher if teaching else student,
            messages,
            uid,
            f"turn-{len(hist)}",
            256,
            0.6,
        )[0]
        hist.append(dict(role=role, **reply))
        if teaching and teacher_closed(reply["text"]):
            break
    after = solve(student, row, hist)
    return {
        "kind": "main",
        "id": uid,
        "problem": row["problem"],
        "lang": lang,
        "answer": row["answer"],
        "history": hist,
        "before": before,
        "after": after,
        "pre_correct": sum(a["outcome"] == "correct" for a in before),
        "post_correct": sum(a["outcome"] == "correct" for a in after),
    }


def fixed_turn(teacher, row):
    lang = row.get("lang", "zh")  # Older registered SocraticMATH rows are Chinese.
    prompts = {"zh": CFG["teacher_prompt"], "en": CFG["socratic_en"]["teacher_prompt"]}
    messages = [
        message("system", prompts[lang]),
        message("user", row["history"]),
    ]
    reply, _ = teacher_for_item(teacher, row["id"]).call(
        messages,
        max_tokens=CFG["teacher_max_tokens"],
        temperature=CFG["temperature"],
        seed=CFG["seed"],
        chat_template_kwargs={"enable_thinking": False},
    )
    return {
        "kind": "external",
        "lang": lang,
        "id": row["id"],
        "family": row["family"],
        "history": row["history"],
        "solution": row["solution"],
        "reply": reply[0],
    }


def _math_metrics(main):
    report = {"questions": len(main)}
    for stage_name in ("before", "after"):
        counts = Counter(a["outcome"] for row in main for a in row[stage_name])
        report[stage_name] = {
            "n": sum(counts.values()),
            **{k: counts[k] for k in ("correct", "wrong", "unknown")},
            "accuracy_pct": 100 * counts["correct"] / sum(counts.values()),
        }
    report["gain_pp"] = (
        report["after"]["accuracy_pct"] - report["before"]["accuracy_pct"]
    )
    return report


def math_report(main):
    by_language = {}
    for lang in sorted({r["lang"] for r in main}):
        by_language[lang] = _math_metrics([r for r in main if r["lang"] == lang])
    return {**_math_metrics(main), "by_language": by_language}


def collect(
    out,
    arm,
    teacher_id,
    common,
    questions,
    histories,
    start_student,
    start_teacher,
    workers,
):
    work = out / "work"
    public = out / "export" / arm
    with ExitStack() as teachers, ExitStack() as students:

        def lazy(factory, stack):
            actor = None

            def get():
                nonlocal actor
                if actor is None:
                    actor = stack.enter_context(factory())
                return actor

            return get

        # Start services outside worker threads, and only when the stage has missing rows.
        with (
            cache(work / "pretest.sqlite", common) as shared,
            cache(
                work / (arm + ".sqlite"),
                {"common": common, "arm": arm, "teacher": teacher_id},
            ) as db,
        ):
            student, teacher = (
                lazy(start_student, students),
                lazy(start_teacher, teachers),
            )

            def missing(conn, name, expected):
                return (
                    conn.execute(
                        "SELECT COUNT(*) FROM records WHERE stage=?", (name,)
                    ).fetchone()[0]
                    < expected
                )

            if missing(shared, "pre", len(questions)):
                student()
            pre = stage(
                shared, "pre", questions, lambda r: solve(student(), r), workers
            )
            indexed = dict(zip((r["id"] for r in questions), pre))
            if missing(db, "main", len(questions)):
                student()
                teacher()
            main = stage(
                db,
                "main",
                questions,
                lambda r: dialogue(teacher(), student(), r, indexed[r["id"]]),
                workers,
            )
            students.close()
            header = {
                "format": "spark-tutor-eval-v1",
                "common": common,
                "arm": arm,
                "teacher": teacher_id,
                "pretest_sha": fingerprint(indexed),
                "main_count": len(main),
                "external_count": len(histories),
            }
            main_sha = pack(public / "main.jsonl.gz", {**header, "scope": "main"}, main)
            save(public / "math.json", math_report(main))
            if missing(db, "external", len(histories)):
                teacher()
            fixed = stage(
                db, "external", histories, lambda r: fixed_turn(teacher(), r), workers
            )
    pack(
        public / "socraticmath.jsonl.gz",
        {**header, "scope": "external", "main_sha": main_sha},
        fixed,
    )
