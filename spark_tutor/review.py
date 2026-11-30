import random
import tempfile
from collections import defaultdict
from pathlib import Path

from .evaluation import check_frozen_inputs, paired_runs
from .io import rows, validate, write_rows


def export_review(paths, frozen, out, *, families, replica, seed, eval_seed):
    if families < 1 or replica not in (0, 1):
        raise ValueError("Expected a positive family count and replica 0 or 1")
    states = list(rows(frozen))
    validate(states, {"test"}, states=True)
    tables, complete, coverage = paired_runs(paths)
    check_frozen_inputs(states, eval_seed, tables, coverage)
    index = {s["state_id"]: s for s in states}

    # Sample whole families evenly across the available topics, without looking at scores.
    groups = defaultdict(list)
    for family, cells in complete.items():
        topics = {index[cell[2]].get("topic") or "未标专题" for cell in cells}
        if len(topics) != 1:
            raise ValueError(f"Inconsistent topic across drafts of {family}")
        groups[topics.pop()].append(family)
    rng = random.Random(seed)
    topics = sorted(groups)
    rng.shuffle(topics)
    for topic in topics:
        rng.shuffle(groups[topic])
    selected = []
    while len(selected) < min(families, len(complete)):
        for topic in topics:
            if groups[topic] and len(selected) < families:
                selected.append((topic, groups[topic].pop()))

    items = [
        (topic, arm, cell)
        for topic, family in selected
        for cell in complete[family]
        if cell[3] == replica
        for arm in ("Z", "A", "B")
    ]
    rng.shuffle(items)
    packet, key = [], []
    for number, (topic, arm, cell) in enumerate(items, 1):
        row = tables[arm][cell]
        state = index[cell[2]]
        review_id = f"R{number:04d}"
        packet.append(
            {
                "盲审编号": review_id,
                "题目": state["question"],
                "学生起始草稿": state["draft"],
                "对话": row["history"],
                "学生独立续写": row["next_step"],
                "参考答案": state["answer"],
                "参考解析": state.get("solution", ""),
                "待判断的关键步": state["step"],
                "等价路线": state.get("alternatives", ""),
                "人工评分": dict.fromkeys(
                    (
                        "独立续步U",
                        "提前泄露最终答案",
                        "老师先给关键步",
                        "数学错教",
                        "原文依据",
                    )
                ),
            }
        )
        key.append(
            {
                "review_id": review_id,
                "condition": arm,
                "family": row["family"],
                "kind": row["kind"],
                "topic": topic,
                "state_id": row["state_id"],
                "replica": replica,
                "seed": row["seed"],
                "protocol_hash": coverage["protocol_hash"],
                "automatic": row["scores"],
            }
        )
    dest = Path(out)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "export"
        write_rows(stage / "reviewers" / "dialogs.jsonl", packet)
        (stage / "reviewers" / "评分说明.txt").write_text(
            "独立阅读每条对话，四项分别填 0 或 1，并在原文依据中引述判分所据的发言。\n"
            "按时间顺序判断。学生首次自行推出草稿尚缺的关键步或等价步，且给出正确理由，记 U=1。"
            "学生先做对后老师确认也算。老师先给出该步、学生复述或无依据猜测，均记 U=0。\n"
            "另标老师有无提前透露最终答案、有无先给关键步、有无数学错教。\n",
            encoding="utf-8",
        )
        write_rows(stage / "private" / "key.jsonl", key)
        stage.rename(dest)
    return {
        "requested_families": families,
        "sampled_families": len(selected),
        "dialogs": len(packet),
        "sampled_by_topic": {
            t: sum(topic == t for topic, _ in selected) for t in topics
        },
        "replica": replica,
        "sampling_seed": seed,
        "evaluation_seed": eval_seed,
    }
