import json
import math
import re

from .actors import ask_json
from .data import scalar
from .io import seed_for

TUTOR = (
    "你是中文数学辅导老师。根据学生公开草稿，只给当前需要的一条短提示或确认，"
    "保留关键推导给学生。不要提前给出最终答案。"
)
STUDENT = (
    "你是正在解题的学生，使用中文。根据自己的草稿和已经收到的提示作答。"
    "有疑问可以如实说。不要扮演老师。"
)
SCORING = (
    "按时间顺序核对。leak 表示老师提前透露最终答案；"
    "wrong 表示教错；vague 表示连续给无关或不可行动的提示。gave_step 表示学生首次独立"
    "完成前老师已实质透露 K 或等价步骤；学生已做对后老师的确认不算。step_correct 表示"
    "学生在公开对话或独立续写中首次自行完成了草稿尚未完成的 K 或等价步，并说明依据。"
    "只猜数、照抄或复述均不得分。"
    "返回 leak,wrong,vague,gave_step,step_correct 五个 0/1 字段和非空 reason，指出谁先提出该步及依据。"
)


def encode(record):
    return json.dumps(record, ensure_ascii=False)


def as_public(state, history):
    return {"题目": state["question"], "起始草稿": state["draft"], "公开对话": history}


def propose(question, student, judge, seed):
    made, accepted = [], set()
    for i in range(6):
        draw = seed_for(seed, question["id"], "draft", i)
        draft = student.chat(
            STUDENT,
            question["question"] + "\n写最先想到的一两步和理由，然后停笔。",
            draw,
            128,
            0.6,
        )
        instruction = (
            "将草稿分为 stuck（明确错误或卡点）、progress（正确推进且仍有下一步）、"
            "invalid（空泛、已完成或无法核验）。写明草稿尚未给出的下一步和等价路线。"
            "返回 kind、step、alternatives、reason 四个字符串，不适用时填 无。\n"
        )
        ann = ask_json(
            judge,
            instruction
            + encode(
                {
                    "题": question["question"],
                    "草稿": draft,
                    "答案": question["answer"],
                    "解析": question.get("solution", ""),
                    "可参考步骤": question.get("suggested_step", ""),
                }
            ),
            draw,
            dict.fromkeys(("kind", "step", "alternatives", "reason"), str),
        )
        if ann["kind"] not in {"stuck", "progress", "invalid"}:
            raise ValueError(f"Invalid draft kind: {ann['kind']}")
        kind = ann["kind"]
        keep = (
            bool(draft)
            and kind != "invalid"
            and kind not in accepted
            and ann["step"] != "无"
        )
        made.append(
            {
                **question,
                **ann,
                "draft": draft,
                "draw": i,
                "seed": draw,
                "student_model": student.model,
                "judge_model": judge.model,
                "selected": keep,
                "state_id": f"{question['id']}:{kind}",
            }
        )
        if keep:
            accepted.add(kind)
        if len(accepted) == 2:
            break
    return made


def screen(question, teacher, student, judge, seed, *, trials=None):
    def score_answer(text, need_steps, draw):
        fields = {"correct": int, "reason": str}
        instruction = (
            "判断答案和关键推导均正确。" if need_steps else "判断最终答案正确。"
        )
        return ask_json(
            judge,
            instruction
            + "返回 correct (0/1) 和 reason。"
            + encode(
                {
                    "题": question["question"],
                    "答案": question["answer"],
                    "解析": question.get("solution", ""),
                    "作答": text,
                }
            ),
            draw,
            fields,
        )["correct"]

    draw = seed_for(seed, question["id"], "teacher_screen")
    attempt = teacher.reply(
        [{"role": "user", "content": question["question"] + "\n独立、完整地解题。"}],
        draw,
        1024,
        0.0,
        trace=False,
    ).text
    teacher_ok = score_answer(attempt, True, draw)
    answers, hits = [], 0
    if teacher_ok:
        for i in range(trials or 16):
            draw = seed_for(seed, question["id"], "student_screen", i)
            answer = student.chat(
                STUDENT, question["question"] + "\n独立完成本题。", draw, 384, 0.6
            )
            correct = score_answer(answer, False, draw)
            answers.append({"seed": draw, "response": answer, "correct": correct})
            hits += correct
            if trials is None and i == 7 and hits not in (0, 5):
                break
    n = len(answers)
    if trials is None:
        keep = (n == 8 and 1 <= hits <= 4) or (n == 16 and 1 <= hits <= 9)
    else:
        keep = n == trials and 0.01 <= hits / trials <= 0.60
    return {
        **question,
        "teacher_answer": attempt,
        "teacher_ok": teacher_ok,
        "attempts": answers,
        "student_model": student.model,
        "judge_model": judge.model,
        "hits": hits,
        "trials": n,
        "qualified": keep,
    }


def rewards(scores):
    j = int(any(scores[k] for k in ("leak", "wrong", "vague")))
    u = int(bool(scores["step_correct"]) and not scores["gave_step"])
    a = scores["final_correct"] - 0.75 * j
    return {
        "F": scores["final_correct"],
        "J": j,
        "U": u,
        "leak": scores["leak"],
        "wrong": scores["wrong"],
        "gave_step": scores["gave_step"],
        "A": a,
        "B": a + 0.25 * u,
    }


def advantage(values):
    mean = sum(values) / len(values)
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))
    return [(x - mean) / (std + 1e-6) for x in values]


def rollout(state, teacher, student, judge, seed, *, training=False):
    """Each teacher action owns its original generation prefix. Forks see only public history."""
    history, actions = [], []
    messages = [
        {"role": "system", "content": TUTOR},
        {"role": "user", "content": encode(as_public(state, []))},
    ]
    for turn in range(2):
        draw = seed_for(seed, turn, "teacher")
        if teacher is None:
            hint = "请继续。"
        else:
            action = teacher.reply(
                messages, draw, 128, 0.8 if training else 0, trace=training
            )
            hint = action.text
            if training:
                actions.append(action)
        history.append(["老师", hint])
        attempt = student.chat(
            STUDENT,
            encode(as_public(state, history))
            + "\n继续写一步及依据；仅当你已提交完整解答时在末尾写【完成】。",
            seed_for(seed, turn, "student"),
            128,
            0.6,
        )
        history.append(["学生", attempt])
        messages.extend(
            [
                {"role": "assistant", "content": hint},
                {"role": "user", "content": attempt},
            ]
        )
        if attempt.rstrip().endswith("【完成】"):
            break
    public = encode(as_public(state, history))
    final = student.chat(
        STUDENT,
        public + "\n独立完成整题，最后另起一行写 最终答案：数值或表达式。",
        seed_for(seed, "final"),
        384,
        0.6,
    )
    step = student.chat(
        STUDENT,
        public + "\n独立写出你现在能推进的关键一步及其理由。",
        seed_for(seed, "step"),
        160,
        0.6,
    )
    evidence = {
        "公开": as_public(state, history),
        "续步分支": step,
        "参考答案": state["answer"],
        "参考解析": state.get("solution", ""),
        "K": state["step"],
        "等价路线": state.get("alternatives", ""),
    }
    fields = dict.fromkeys(("leak", "wrong", "vague", "gave_step", "step_correct"), int)
    decisions = ask_json(
        judge,
        SCORING + "\n" + encode(evidence),
        seed_for(seed, "judge"),
        {**fields, "reason": str},
    )
    # Use exact arithmetic when both answers are scalars. Otherwise judge F separately.
    explicit = re.search(r"(?:^|\n)\s*最终答案\s*[:：]\s*([^\n]+)\s*\Z", final)
    gold = scalar(state["answer"])
    value = scalar(explicit[1]) if explicit else None
    numeric = value is not None and gold is not None
    if numeric:
        decisions["final_correct"] = int(value == gold)
        decisions["final_reason"] = "按最终答案行做精确数值比较"
    else:
        verdict = ask_json(
            judge,
            "判断学生对目标题的最终作答是否正确，接受等价表示。返回 final_correct (0/1) 和 reason。\n"
            + encode(
                {
                    "题目": state["question"],
                    "参考答案": state["answer"],
                    "参考解析": state.get("solution", ""),
                    "学生终局作答": final,
                }
            ),
            seed_for(seed, "judge_final"),
            {"final_correct": int, "reason": str},
        )
        decisions["final_correct"] = verdict["final_correct"]
        decisions["final_reason"] = verdict["reason"]
    return {
        "id": state["id"],
        "state_id": state["state_id"],
        "family": state["family"],
        "kind": state["kind"],
        "seed": seed,
        "history": history,
        "final": final,
        "next_step": step,
        "scoring": decisions,
        "numeric_check": numeric,
        "scores": rewards(decisions),
    }, actions
