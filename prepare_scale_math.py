"""Build the Chinese math training queue and 500-question holdout on CPU."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile

from prepare_local_math import IMAGE, LEAK, NO_ANSWER, families, mixed_order
from spark_tutor.data import scalar
from spark_tutor.io import digest, rows, write_rows


FOCUS = ("函数", "数列")
NEIGHBORS = (
    ("圆锥曲线", r"圆锥曲线|椭圆|双曲线|抛物线|离心率|准线方程"),
    (
        "三角与解三角形",
        r"三角恒等|三角变换|正弦定理|余弦定理|正弦|余弦|正切|二倍角|半角公式|(?:\\(?:sin|cos|tan))\b",
    ),
    (
        "向量与立体几何",
        r"平面向量|空间向量|单位向量|数量积|方向向量|法向量|二面角|异面直线|三棱锥|四棱锥|三棱柱",
    ),
    (
        "不等式与解析法",
        r"基本不等式|均值不等式|柯西不等式|线性规划|可行域|含参不等式|指数方程|对数方程",
    ),
    (
        "计数与概率",
        r"二项式定理|二项展开式|二项式系数|条件概率|互斥事件|独立事件|随机变量|分布列|数学期望|超几何分布|二项分布|排列组合",
    ),
    ("复数", r"复数|复平面|实部|虚部|纯虚数|共轭复数"),
)


def topic(text):
    if re.search(
        r"数列|等差中项|等比中项|通项公式|前\s*.{0,7}\s*项和|[ab]_\{?n\s*\+\s*1", text
    ):
        return "数列"
    if re.search(
        r"函数|导数|单调区间|奇偶性|极值点|零点个数|定义域|值域|[fg]\s*(?:\\left\s*)?\(\s*x\s*(?:\\right\s*)?\)",
        text,
    ):
        return "函数"
    return None


def training_topic(text):
    return topic(text) or next(
        (name for name, pattern in NEIGHBORS if re.search(pattern, text)), None
    )


def has_scope(text):
    return (
        bool(re.search(r"[\u4e00-\u9fff]", text))
        and not IMAGE.search(text)
        and not LEAK.search(text)
        and not re.search(
            r"偏导|矩阵|泰勒|傅里叶|微分方程|复变|概率密度|积分|拉普拉斯|编程|Python|生成函数|复杂度|大学数学|特征值|线性空间|\\(?:int|iint|iiint|partial|nabla|limsup)\b",
            text,
            re.I,
        )
    )


def boxed_answers(text):
    values = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            if not depth:
                values.append(text[start:end].strip())
                break
    return values


def constant_expression(value):
    # Recognize candidate notation, without evaluating text from a dataset.
    symbols = re.sub(
        r"\\(?:sqrt|dfrac|tfrac|frac|pi|cdot|times|left|right)\b|(?<![a-z])(?:sqrt|pi)(?![a-z])",
        "",
        value,
    )
    return bool(
        re.fullmatch(r"[0-9.\s+*/^(){}−-]*", symbols) and re.search(r"\d|pi", value)
    )


def cmid_items(path):
    for r in rows(path):
        q, sol = r["query"].strip(), r["response"].strip()
        label = training_topic(q)
        if not label or not has_scope(q) or not sol:
            continue
        if re.search(r"小升初|中考|初中|小学|[七八九]年级|反比例函数", q):
            continue
        # Keep a single target per family. Multiple independently boxed results need review.
        if re.search(r"(?:^|[\n；;])\s*(?:\(\s*2\s*\)|（\s*2\s*）)", q):
            continue
        if re.search(
            r"题目有误|题意不明|题目.{0,3}信息不足|题目存在.{0,4}(?:错误|矛盾)|无法唯一确定",
            sol,
        ):
            continue
        boxes = boxed_answers(sol)
        if len(set(boxes)) > 1:
            ending = re.split(r"最终答案|最终结果", sol)
            boxes = boxed_answers(ending[-1]) if len(ending) > 1 else []
        if not boxes or len(set(boxes)) != 1:
            continue
        gold = boxes[-1]
        if not gold or len(gold) > 150:
            continue
        letter = re.fullmatch(r"(?:\\(?:text|mathrm)\{)?([A-D])\}?", gold)
        if letter:
            parts = re.findall(
                r"(?:^|[\s$（(])([A-D])\s*[.、．)）:：]\s*(.*?)(?=(?:\s+[（(]?[A-D]\s*[.、．)）:：])|\Z)",
                q,
                re.S,
            )
            opts = dict(parts)
            if len(opts) < 3 or len(opts) != len(parts) or letter[1] not in opts:
                continue
            candidates = [scalar(v.strip()) for v in opts.values()]
            if None in candidates or len(set(candidates)) != len(candidates):
                continue
            gold = opts[letter[1]].strip()
        number = scalar(gold)
        if label not in FOCUS and number is None and not constant_expression(gold):
            continue
        if number is None and (
            re.search(r"[\u4e00-\u9fff]|\\\\|\\(?:begin|end|text)\b", gold)
            or not re.search(r"[a-zA-Z0-9]", gold)
        ):
            continue
        yield {
            "id": "cmid:" + r["id"],
            "question": q,
            "answer": str(number) if number is not None else gold,
            "solution": sol,
            "source": "cmid",
            "topic": label,
            "split": "train",
            "stage": "高中专题候选（规则匹配）",
            "answer_type": "rational" if number is not None else "expression",
            "reference_status": "从题库参考回复抽取 boxed 结果，待独立核验",
        }


def conic_items(path):
    partition = path.stem
    for idx, r in enumerate(json.loads(path.read_text())):
        q = r["text"].strip()
        base = {
            "id": f"conic10k:{partition}:{idx}",
            "question": q,
            "source": "conic10k",
        }
        if partition != "train":
            # Protect the entire official dev/test, including rows with missing labels.
            yield {**base, "external": True, "split": "external_reserve"}
            continue
        gold, sol = r["answer_expressions"].strip(), r["process"].strip()
        number = scalar(gold)
        if not has_scope(q) or not gold or not sol:
            continue
        if number is None and not constant_expression(gold):
            continue
        yield {
            **base,
            "split": "train",
            "topic": "圆锥曲线",
            "stage": "高中",
            "answer": str(number) if number is not None else gold,
            "answer_type": "rational" if number is not None else "expression",
            "solution": sol,
            "reference_status": "作者答案与非空解题过程，待师生筛选",
        }


def render_spans(spans):
    return "".join(("$" + s["c"] + "$") if s["t"] == "latex" else s["c"] for s in spans)


def intact_latex(math):
    if re.search(r"\\(?:d?frac|tfrac)\b", math) and re.search(r"}\s*\\{", math):
        return False
    depth = 0
    for token in re.finditer(r"(?<!\\)[{}]", math):
        depth += 1 if token[0] == "{" else -1
        if depth < 0:
            return False
    return depth == 0


def bank_items(path):
    for r in json.loads(path.read_text()):
        opts = r.get("options") or []
        stem, ans = r["stem"], r.get("answer") or []
        segments = stem + ans + [s for opt in opts for s in opt["segs"]]
        text = render_spans([s for s in stem if s["t"] in ("text", "latex")]).strip()
        base = {
            "id": f"gkbank:{r['id']}",
            "source": "gaokao_math_bank",
            "external": True,
            "question": text,
        }
        guard = {**base, "split": "external_reserve"}
        label = topic(text)
        if (
            not label
            or not has_scope(text)
            or not ans
            or any(
                s["t"] not in ("text", "latex")
                or (s["t"] == "latex" and not intact_latex(s["c"]))
                for s in segments
            )
        ):
            yield guard
            continue
        gold = render_spans(ans).strip()
        if gold.strip("$。 .") in NO_ANSWER or re.search(r"见解析|答案略", gold):
            yield guard
            continue
        if opts:
            if any(not render_spans(o["segs"]).strip() for o in opts):
                yield guard
                continue
            text += "\n" + "\n".join(
                o["label"] + ". " + render_spans(o["segs"]) for o in opts
            )
        elif r["qtype"] == "选择":
            yield guard
            continue
        yield {
            **base,
            "split": "test",
            "stage": "高中",
            "topic": label,
            "form": r["qtype"],
            "question": text,
            "answer": gold,
            "solution": "",
            "year": r["year"],
            "paper": r["paper_name"],
            "paper_id": r["paper_id"],
            "seq": r["seq"],
            "reference_status": "原库答案，目标小问和评分点待核验",
        }


def save_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(data, out):
    for name in ("sources.lock.json", "scale.sources.lock.json"):
        for repo in json.loads((data / name).read_text()).values():
            for f in repo["files"]:
                if file_hash(data / f["path"]) != f["sha256"]:
                    raise ValueError("Changed source: " + f["path"])
    pilot = data / "ready"
    pilot_files = json.loads((pilot / "manifest.json").read_text())["files"]
    indexed = {}
    old_test = set()
    reserved = set()
    for rel, spec in sorted(pilot_files.items()):
        file = pilot / rel
        if file.parent.name not in {
            "student_calibration",
            "placement",
            "dev",
            "test",
            "external_reserve",
            "train",
        }:
            continue
        if file_hash(file) != spec["sha256"]:
            raise ValueError("Changed pilot split: " + rel)
        for q in rows(file):
            if file.parent.name == "train":
                if file.stem != "high":
                    continue
                label = (
                    q["topic"] if q["topic"] in FOCUS else training_topic(q["question"])
                )
                if not label or not has_scope(q["question"]):
                    continue
                q["topic"] = label
                q["answer_type"] = "rational"
                q["reference_status"] = "CMM 数值与原始解析，待师生难度筛选"
            elif file.parent.name == "test" and file.stem == "high":
                old_test.add(q["id"])
            else:
                reserved.add(q["id"])
            indexed[q["id"]] = q
    for path, reader in (
        (data / "raw/gaokao_math_bank/questions.json", bank_items),
        (data / "raw/conic10k/dev.json", conic_items),
        (data / "raw/conic10k/test.json", conic_items),
        (data / "raw/conic10k/train.json", conic_items),
        (data / "raw/cmid/train.jsonl", cmid_items),
    ):
        for q in reader(path):
            if q["id"] in indexed:
                raise ValueError(f"Duplicate source ID {q['id']}")
            indexed[q["id"]] = q
    raw_counts = Counter(q["source"] for q in indexed.values())
    groups, edges = families(indexed.values())
    train, test, audit = [], [], []
    for group in groups:
        ids = {q["id"] for q in group}
        family = "s-" + digest(sorted(ids))[:20]
        protected = [q for q in group if q.get("external") or q["id"] in reserved]
        if protected:
            choices = [
                q
                for q in protected
                if q["id"] in old_test
                or (q["source"] == "gaokao_math_bank" and q["split"] == "test")
            ]
            # A family used for development or calibration can never become a test question.
            if any(q["id"] in reserved and not q.get("external") for q in protected):
                choices = []
            choices.sort(
                key=lambda q: (
                    q["id"] not in old_test,
                    q.get("form") == "选择",
                    q["id"],
                )
            )
            dest = test
        else:
            choices = sorted(
                group,
                key=lambda q: (
                    q["topic"] not in FOCUS,
                    q["answer_type"] != "rational",
                    q["source"] == "cmid",
                    q["id"],
                ),
            )
            dest = train
        if choices:
            dest.append(dict(choices[0], family=family))
        if len(group) > 1:
            audit.append(
                {
                    "family": family,
                    "ids": sorted(ids),
                    "representative": choices[0]["id"] if choices else None,
                    "protected": bool(protected),
                }
            )
    test_order = mixed_order(test, ("topic", "form"), 42)
    chosen = []
    for label in FOCUS:
        eligible = [q for q in test_order if q["topic"] == label]
        eligible.sort(key=lambda q: q["id"] not in old_test)
        chosen.extend(eligible[:250])
    if len(chosen) != 500:
        raise ValueError(f"Only {len(chosen)} test families")
    # Fill from core numeric questions first. Use adjacent numeric topics before
    # core symbolic targets, whose accepted equivalences need separate review.
    for q in train:
        group = "core" if q["topic"] in FOCUS else "adjacent"
        q["screen_tier"] = f"{group}_{q['answer_type']}"
    queue = []
    tiers = (
        "core_rational",
        "adjacent_rational",
        "core_expression",
        "adjacent_expression",
    )
    for tier in tiers:
        queue.extend(
            mixed_order(
                [q for q in train if q["screen_tier"] == tier], ("topic", "source"), 42
            )
        )
    write_rows(out / "test.questions.jsonl", chosen)
    write_rows(out / "candidate.questions.jsonl", queue)
    write_rows(
        out / "first10000.candidate_ids.jsonl",
        (
            {
                "rank": rank,
                **{k: q[k] for k in ("id", "family", "source", "topic", "screen_tier")},
            }
            for rank, q in enumerate(queue[:10000], 1)
        ),
    )
    ids = {q["id"] for q in chosen}
    write_rows(
        out / "test.reserve.jsonl", [q for q in test_order if q["id"] not in ids]
    )
    for start in range(0, len(queue), 64):
        write_rows(
            out / "screen" / f"part-{start // 64:04}.jsonl", queue[start : start + 64]
        )
    write_rows(out / "merged_families.jsonl", audit)
    write_rows(out / "similarity_matches.jsonl", edges)
    info = {
        "target_training_bank": 10000,
        "target_run_families": 2000,
        "test_count": len(chosen),
        "seed": 42,
        "static_candidates": len(queue),
        "rational_candidates": sum(q["answer_type"] == "rational" for q in queue),
        "expression_candidates": sum(q["answer_type"] == "expression" for q in queue),
        "screen_tiers_in_order": list(tiers),
        "training_by_tier": Counter(q["screen_tier"] for q in queue),
        "first10000_by_tier": Counter(q["screen_tier"] for q in queue[:10000]),
        "eligible_test_pool": len(test),
        "pilot_test_retained": len(old_test & ids),
        "input_representations_by_source": raw_counts,
        "training_by_source": Counter(q["source"] for q in queue),
        "training_by_topic": Counter(q["topic"] for q in queue),
        "test_by_topic": Counter(q["topic"] for q in chosen),
        "test_by_source": Counter(q["source"] for q in chosen),
        "test_by_form": Counter(q["form"] for q in chosen),
        "candidate_digest": digest(queue),
        "test_digest": digest(chosen),
        "pilot_manifest_sha256": file_hash(pilot / "manifest.json"),
        "scale_sources_lock_sha256": file_hash(data / "scale.sources.lock.json"),
    }
    save_json(out / "manifest.json", info)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / "scale"
        staged.mkdir()
        info = prepare(args.data, staged)
        staged.rename(args.out)
        print(json.dumps(info, ensure_ascii=False, indent=2))
