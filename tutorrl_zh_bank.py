"""Static, Chinese-only training bank for TutorRL. All answer fields stay private."""

import ast
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import operator
import re
import unicodedata

from prepare_local_math import IMAGE, LEAK, fingerprint, mixed_order, topic_of
from prepare_scale_math import file_hash
from spark_tutor.data import scalar
from spark_tutor.io import rows

BANK_NAME = "tutorrl_zh_mixed_v2"
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
AMBIGUOUS = re.compile(
    r"分别(?:求|是|有|为)|证明|求证|判断[对正]|选择正确|保留.{0,4}小数|精确到|近似值|约等于|[（(]\s*[12一二]\s*[)）][.、\s]*(?:求|算|证)|百分之几|多少[%％]|谁.{0,6}[多快慢高]|____.{0,45}____",
    re.S,
)
INSTRUCTIONS = re.compile(r"^(?:题目内容|题目描述|问题描述|题目)\s*[:：]\s*")
CJK = re.compile(r"[\u3400-\u9fff]")
REVIEW = Path(__file__).resolve().parent / "config/spark/data_review.json"


def stem(question):
    if isinstance(question, dict):
        question = question["题目内容"]
    return fingerprint(INSTRUCTIONS.sub("", question.strip()).partition("选项:")[0])


def arithmetic(text):
    """Evaluate the source equation with exact fractions and a small arithmetic grammar."""
    expr = unicodedata.normalize("NFKC", text).strip().removeprefix("x=").strip()
    if not expr or len(expr) > 350 or not re.fullmatch(r"[\d.()+*/^%\s\-]+", expr):
        raise ValueError("unknown expression")
    expr = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", expr).replace("^", "**")
    tree = ast.parse(expr, mode="eval").body

    def number(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            result = Fraction(ast.get_source_segment(expr, n))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            result = number(n.operand)
            return -result if isinstance(n.op, ast.USub) else result
        elif isinstance(n, ast.BinOp):
            left, right = number(n.left), number(n.right)
            if isinstance(n.op, ast.Pow) and right.denominator == 1 and abs(right) <= 8:
                result = left ** int(right)
            elif type(n.op) in OPS:
                result = OPS[type(n.op)](left, right)
            else:
                raise ValueError("unsupported operator")
        else:
            raise ValueError("unsupported expression")
        if max(result.numerator.bit_length(), result.denominator.bit_length()) > 128:
            raise ValueError("unusable numeric target")
        return result

    return number(tree), isinstance(tree, ast.BinOp)


def source_steps(equation, question):
    """Count binary operations; explicit quantity literals are not solution steps."""
    expr = unicodedata.normalize("NFKC", equation).removeprefix("x=").strip()
    expr = re.sub(r"(\d+(?:\.\d+)?)%", "q", expr).replace("^", "**")
    compact = unicodedata.normalize("NFKC", re.sub(r"\s+", "", question))
    for ratio in set(re.findall(r"\d+/\d+", compact)):
        expr = re.sub(r"(?<![\d.])" + re.escape(ratio) + r"(?![\d.])", "q", expr)
    count = 0
    for n in ast.walk(ast.parse(expr, mode="eval")):
        if not isinstance(n, ast.BinOp):
            continue
        left, right = getattr(n.left, "value", None), getattr(n.right, "value", None)
        if isinstance(n.op, ast.Mult) and 1 in (left, right):
            continue
        if isinstance(n.op, ast.Div) and right == 1:
            continue
        if isinstance(n.op, (ast.Add, ast.Sub)) and right == 0:
            continue
        count += 1
    return count


def tal_question(text):
    plain = text.strip().replace("$$", "$")
    return re.sub(r"^【[^】]{1,60}第[^】]{1,20}题】", "", plain).strip()


def tal_numbers(r):
    options = {}
    for group in r["answer_option_list"]:
        if len(group) != 1:
            return None
        option = group[0]
        label = option["aoVal"]
        number = scalar(tal_question(option["content"]))
        if label in options or number is None or number in options.values():
            return None
        options[label] = number
    if len(options) < 2 or r["answer_value"] not in options:
        return None
    return options


def text_issue(question):
    if len(CJK.findall(question)) < 3 or re.search(
        r"(?:[A-Za-z]{2,} ){4}[A-Za-z]{2,}", question
    ):
        return "非中文题面"
    if IMAGE.search(question) or LEAK.search(question) or "�" in question:
        return "图表依赖、含答案或文字损坏"
    if re.search(
        r"(?:概率|利率|折扣|速度|比例|质量|体积|长度|面积|半径|直径)(?:为|是)\s*[,，;；]",
        question,
    ):
        return "题面条件数值缺失"
    if AMBIGUOUS.search(question) or len(re.findall(r"[?？]", question)) > 1:
        return "多问、比较、近似或答案格式不明确"
    return None


def grams(s):
    return {s[i : i + 5] for i in range(len(s) - 4)}


class HeldOut:
    def __init__(self, tutor_questions):
        self.exact = set()
        self.tutor_grams = []
        self.index = defaultdict(list)
        for s in sorted({stem(q) for q in tutor_questions}):
            self.exact.add(s)
            group = grams(s)
            for g in group:
                self.index[g].append(len(self.tutor_grams))
            self.tutor_grams.append(group)

    def contains(self, s):
        if s in self.exact:
            return True
        group = grams(s)
        counts = Counter(i for g in group for i in self.index.get(g, ()))
        for i, overlap in counts.items():
            other = self.tutor_grams[i]
            union = len(group) + len(other) - overlap
            shorter = min(len(group), len(other))
            if overlap >= 0.7 * union or (shorter >= 18 and overlap >= 0.9 * shorter):
                return True
        return False


def build(data, tutor_questions):
    raw = data / "raw"
    tal = raw / "tal_scq5k/ch_single_choice_constructed_5K"
    held = HeldOut(tutor_questions)
    hashes = {}
    reviewed = json.loads(REVIEW.read_text())
    for path in (raw / "cmm/train_data.jsonl", raw / "conic10k/train.json"):
        hashes[str(path.relative_to(data))] = file_hash(path)

    def inputs(path):
        hashes[str(path.relative_to(data))] = file_hash(path)
        return rows(path)

    for path, field in [
        (raw / "ape210k/data/valid.ape.json", "original_text"),
        (raw / "ape210k/data/test.ape.json", "original_text"),
        (raw / "cmm/test_data.jsonl", "question"),
        (raw / "cjeval/test_初中数学.json", "ques_content"),
        (raw / "cjeval/official_splits/valid_初中数学.json", "ques_content"),
        (raw / "cmath/cmath_dev.jsonl", "question"),
        (raw / "cmath/cmath_test.jsonl", "question"),
        (data / "scale/test.questions.jsonl", "question"),
        (data / "scale/test.reserve.jsonl", "question"),
    ]:
        held.exact.update(stem(r[field]) for r in inputs(path))
    for name in ("dev", "placement", "student_calibration"):
        for path in sorted((data / "ready" / name).glob("*.jsonl")):
            held.exact.update(stem(r["question"]) for r in inputs(path))
    for split in ("dev", "test"):
        path = raw / f"conic10k/{split}.json"
        hashes[str(path.relative_to(data))] = file_hash(path)
        held.exact.update(stem(r["text"]) for r in json.loads(path.read_text()))
    held.exact.update(
        stem(tal_question(r["problem"]))
        for r in inputs(tal / "ch_single_choice_test_2K.jsonl")
    )
    rejected, accepted, duplicate_ids, input_counts = (
        defaultdict(Counter),
        {},
        set(),
        Counter(),
    )

    def add(source, key, question, answer, stage, topic, reference, evidence):
        fingerprinted = stem(question)
        family = "zh-" + hashlib.sha256(fingerprinted.encode()).hexdigest()[:24]
        why = text_issue(question)
        if family in reviewed:
            why = "抽查发现错标、条件缺失或歧义的题族"
        if why is None and held.contains(fingerprinted):
            why = "与封存题同模板或与辅导评测近重复"
        if why is None and (key in duplicate_ids or fingerprinted in accepted):
            why = "已收录同题族"
        if why:
            rejected[source][why] += 1
            return
        duplicate_ids.add(key)
        accepted[fingerprinted] = dict(
            id=key,
            family=family,
            source=source,
            source_split="train",
            stage=stage,
            topic=topic,
            problem=question,
            answer=str(answer),
            reference_status=reference,
            reference=evidence,
        )

    # These official-train CMM rows already passed the local held-out-family allocation.
    for stage in ("primary", "middle", "high"):
        for r in inputs(data / f"ready/train/{stage}.jsonl"):
            input_counts["cmm"] += 1
            val = scalar(r["answer"])
            sol = r["solution"].strip()
            if val is None or len(CJK.findall(sol)) < 3:
                rejected["cmm"]["缺少单数值答案或中文解析"] += 1
                continue
            add(
                "cmm",
                r["id"],
                r["question"],
                val,
                {"primary": "小学", "middle": "初中", "high": "高中"}[stage],
                r["topic"],
                "CMM 原库答案及中文解析",
                sol,
            )

    for r in inputs(data / "scale/candidate.questions.jsonl"):
        if r["source"] != "conic10k":
            continue
        input_counts["conic10k"] += 1
        val = scalar(r["answer"])
        if val is None or not r["solution"].strip():
            rejected["conic10k"]["非单一有理数或缺参考解"] += 1
            continue
        add(
            "conic10k",
            r["id"],
            r["question"],
            val,
            "高中",
            r["topic"],
            r["reference_status"],
            r["solution"],
        )

    for r in inputs(tal / "ch_single_choice_train_3K.jsonl"):
        source = "tal_scq5k"
        input_counts[source] += 1
        options = tal_numbers(r)
        sol = "\n".join(r["answer_analysis"]).strip()
        if not options or len(CJK.findall(sol)) < 3:
            rejected[source]["选项数值不唯一、不完整或缺中文解析"] += 1
            continue
        stage = {"prime": "小学", "mid": "初中", "high": "高中"}[
            r["dataset_name"].split("_")[0]
        ]
        question = (
            tal_question(r["problem"])
            + "\n"
            + "\n".join(f"{k}. {v}" for k, v in options.items())
        )
        add(
            source,
            "tal_scq5k:" + r["queId"],
            question,
            options[r["answer_value"]],
            stage,
            topic_of({"question": question, "source_topic": "竞赛综合"}),
            "好未来原库正确选项数值及解析",
            sol,
        )

    ape_train = raw / "ape210k/data/train.ape.json"
    exact_answers = {}
    conflicting = set()
    for r in inputs(ape_train):
        gold = scalar(r["ans"])
        if gold is None:
            continue
        q = re.sub(r"\s+", "", unicodedata.normalize("NFKC", r["original_text"]))
        if exact_answers.setdefault(q, gold) != gold:
            conflicting.add(stem(r["original_text"]))
    for r in rows(ape_train):
        source = "ape210k"
        input_counts[source] += 1
        q = r["original_text"].strip()
        if stem(q) in conflicting:
            rejected[source]["同一题面对应不同原库数值的题族"] += 1
            continue
        why = text_issue(q)
        if why:
            rejected[source][why] += 1
            continue
        val = scalar(r["ans"])
        if val is None:
            rejected[source]["非可直接核验的有理数答案"] += 1
            continue
        try:
            calc, operation = arithmetic(r["equation"])
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            rejected[source]["算式超出精确核验范围"] += 1
            continue
        if not operation or calc != val:
            rejected[source]["常数标签或原算式与答案不符"] += 1
            continue
        if "3.14" in r["equation"] and "3.14" not in q:
            rejected[source]["未明确圆周率取值"] += 1
            continue
        if source_steps(r["equation"], q) < 2:
            rejected[source]["原算式少于两次数学运算"] += 1
            continue
        add(
            source,
            "ape210k:" + r["id"],
            q,
            val,
            "小学",
            topic_of({"question": q}),
            "原库算式按有理数精确复算，与原库答案一致",
            r["equation"],
        )
    result = mixed_order(list(accepted.values()), ["stage"], 42)
    counts = Counter(r["source"] for r in result)
    assert all(
        input_counts[k] == counts[k] + sum(rejected[k].values()) for k in input_counts
    )
    return result, dict(
        reviewed_exclusions=reviewed,
        review_sha256=file_hash(REVIEW),
        ape_conflicting_families=len(conflicting),
        source_inputs=hashes,
        considered=input_counts,
        rejected=rejected,
        source_revisions={
            "ape210k": "52c52ebb517fdcd3dc69e908cc45f8bb0a121094",
            "tal_scq5k": "8a66d6e14c65ba002beda39747e6b7c43bd2d472",
            "cmm": "5b227e818a47ebfd0090b4fdcaac38cbf8cb7aa3",
            "conic10k": "9458b879e82e57d37ecc94dea09676d59a160483",
            "cjeval": "590fb8f34239f642324b806b68374c303fe643bf",
            "socraticmath": "837da0bb0a4a99fc3397ff60cd13616c8ba3a5d9",
        },
    )
