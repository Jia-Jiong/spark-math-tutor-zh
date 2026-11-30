from .actors import ask_json
from .classroom import STUDENT, as_public, encode
from .io import require_text, seed_for


def responses(states, student, judge, seed):
    for state in states:
        require_text(state, "expert_hint")
        for rep in range(2):
            draw = seed_for(seed, state["state_id"], "calibrate", rep)
            for arm, hint in (
                ("neutral", "请继续。"),
                ("expert", state["expert_hint"]),
            ):
                public = as_public(state, [["老师", hint]])
                answer = student.chat(
                    STUDENT, encode(public) + "\n只写下一步并说明理由。", draw, 160, 0.6
                )
                rubric = "判学生有依据地独立完成 K 或等价步记 correct=1。提示已代做或学生复述记 0。返回 correct 和 reason。"
                score = ask_json(
                    judge,
                    rubric
                    + encode(
                        {
                            "公开": public,
                            "学生续写": answer,
                            "K": state["step"],
                            "等价路线": state.get("alternatives", ""),
                            "答案": state["answer"],
                        }
                    ),
                    seed_for(draw, "judge"),
                    {"correct": int, "reason": str},
                )
                yield {
                    "family": state["family"],
                    "state_id": state["state_id"],
                    "replica": rep,
                    "student": student.model,
                    "judge": judge.model,
                    "condition": arm,
                    "seed": draw,
                    "answer": answer,
                    **score,
                }


def solve(questions, policy, judge, seed, tokens, thinking):
    for q in questions:
        draw = seed_for(seed, q["id"], "independent")
        text = policy.reply(
            [{"role": "user", "content": q["question"] + "\n请独立作答并写出推导。"}],
            draw,
            tokens,
            0,
            trace=False,
        ).text
        score = ask_json(
            judge,
            "核对最终答案和关键推导，分别输出 answer_ok、reasoning_ok 两个 0/1 和 reason。"
            + encode(
                {
                    "题": q["question"],
                    "参考答案": q["answer"],
                    "解析": q.get("solution", ""),
                    "作答": text,
                }
            ),
            draw,
            {"answer_ok": int, "reasoning_ok": int, "reason": str},
        )
        yield {
            "id": q["id"],
            "family": q["family"],
            "split": q["split"],
            "seed": draw,
            "thinking": thinking,
            "judge": judge.model,
            "budget": tokens,
            "response": text,
            **score,
        }
