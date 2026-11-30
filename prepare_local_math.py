"""Prepare the Spark pilot using registered data files and CPU text processing."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unicodedata

from spark_tutor.data import prepare_bigmath, prepare_cmm, prepare_external
from spark_tutor.io import digest, rows, validate, write_rows

STAGES = {"高中": "high", "初中": "middle", "小学高年级": "primary"}
IMAGE = re.compile(
    r"如[下左右上]?图|图中|图示|见图|下[列面]?图[所示中]|上图|右图|左图|上表|下表|<img|!\[|\\includegraphics|【图片】|<image>",
    re.I,
)
LEAK = re.compile(
    r"参考答案|正确答案|【答案】|【解析】|答案\s*(?:为|是|[:：]|[0-9A-D])"
)
NO_ANSWER = {"", "略", "无", "见解析", "详见解析", "见分析", "null", "None"}
TOPICS = (
    ("数列", r"数列|等差|等比"),
    ("函数", r"函数|导数"),
    ("方程与不等式", r"方程|不等式"),
    ("比例与百分数", r"百分|折扣|成正比|成反比|比例"),
    ("几何与度量", r"三角形|四边形|周长|面积|体积|半径|直径|角度"),
    ("统计与概率", r"概率|统计|平均数|中位数|众数"),
    ("数量关系", r"每[天小时辆人]|速度|路程|相遇|单价|一共|剩下"),
)


def fingerprint(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.split(r"\n\s*a[.、]\s*|选项\s*:", text, maxsplit=1)[0]
    text = re.sub(
        r"^\s*(?:题目内容\s*:\s*|\d+[.、]\s*(?:\(\s*\d+\s*分\s*\))?\s*)", "", text
    )
    text = re.sub(r"\\(?:left|right|displaystyle|mathrm|mathbf|text)\b", "", text)
    text = re.sub(r"[\s{}$，,。；;:：?!？！]", "", text)
    return re.sub(r"\d+(?:\.\d+)?", "#", text)


def topic_of(q):
    return next(
        (topic for topic, pattern in TOPICS if re.search(pattern, q["question"])),
        q.get("source_topic") or "其他",
    )


def static_issue(q):
    text = q["question"]
    if IMAGE.search(text):
        return "疑似依图表"
    if LEAK.search(text):
        return "题面含答案提示"
    if not text.strip() or "\ufffd" in text:
        return "题面缺损"
    if str(q["answer"]).strip() in NO_ANSWER:
        return "缺少独立参考答案"
    if q["source"] == "cmath" and q.get("reasoning_step", 0) < 2:
        return "官方标为单步"
    if q["source"] == "cjeval" and q["form"] == "单选题":
        return "初中评测优先解答与填空"
    return None


def families(items):
    """Group number-masked stems and likely variants; log the evidence for review."""
    parent = {q["id"]: q["id"] for q in items}

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen, postings, ngrams, texts, edges = {}, defaultdict(list), {}, {}, []
    for q in items:
        key, text = q["id"], fingerprint(q["question"])
        if not text:
            continue
        grams = {text[i : i + 5] for i in range(len(text) - 4)}
        matches = []
        if text in seen:
            matches.append((seen[text], "规范化或换数同题", 1.0))
        elif len(grams) >= 12:
            overlaps = Counter(other for g in grams for other in postings[g])
            for other, overlap in overlaps.items():
                short = min(len(grams), len(ngrams[other]))
                union = len(grams) + len(ngrams[other]) - overlap
                similarity = overlap / union
                if similarity >= 0.70:
                    matches.append((other, "五字片段相似", round(similarity, 4)))
                elif short >= 22 and overlap / short >= 0.87:
                    span = SequenceMatcher(
                        None, text, texts[other], autojunk=False
                    ).find_longest_match()
                    if span.size >= 0.65 * min(len(text), len(texts[other])):
                        matches.append(
                            (other, "疑似小问或包含", round(overlap / short, 4))
                        )
        for other, reason, score in sorted(matches):
            parent[root(key)] = root(other)
            edges.append(
                {"id": key, "other": other, "basis": reason, "similarity": score}
            )
        if text not in seen:
            seen[text] = key
            if len(grams) >= 12:
                texts[key], ngrams[key] = text, grams
                for gram in grams:
                    postings[gram].append(key)
    groups = defaultdict(list)
    for q in items:
        groups[root(q["id"])].append(q)
    return groups.values(), edges


def mixed_order(records, strata, seed):
    buckets = defaultdict(list)
    for q in records:
        buckets[tuple(str(q.get(s, "")) for s in strata)].append(q)
    ordered = []
    for key, bucket in buckets.items():
        bucket.sort(key=lambda q: digest([seed, q["id"]]))
        for position, q in enumerate(bucket):
            ordered.append((position, digest([seed, key]), q))
    return [q for _, _, q in sorted(ordered, key=lambda t: t[:2])]


def prepare(root, index, out, seed):
    lock = json.loads((root / "sources.lock.json").read_text())
    for source in lock.values():
        for f in source["files"]:
            if (
                hashlib.sha256((root / f["path"]).read_bytes()).hexdigest()
                != f["sha256"]
            ):
                raise ValueError("Source hash mismatch: " + f["path"])
    raw = root / "raw"
    items = [
        {**q, "source": "cmm"} for q in prepare_cmm(raw / "cmm/train_data.jsonl", index)
    ]
    for source, pattern in (
        ("gaokao", "*.json"),
        ("cjeval", "*.json"),
        ("cmath", "cmath_test.jsonl"),
    ):
        for path in sorted((raw / source).glob(pattern)):
            items.extend(
                {**q, "source": source} for q in prepare_external(path, source)
            )
    for q in items:
        q["topic"] = topic_of(q)
    groups, matches = families(items)
    kept, excluded = [], []
    for group in groups:
        fid = "f-" + digest(sorted(q["id"] for q in group))[:20]
        has_external = any(q.get("external") for q in group)
        eligible = []
        for q in group:
            q["family"] = fid
            reason = static_issue(q)
            if has_external and not q.get("external"):
                reason = "与外部评测属于同一候选题族"
            if reason:
                excluded.append({"id": q["id"], "family": fid, "reason": reason})
            else:
                eligible.append(q)
        if eligible:
            eligible.sort(
                key=lambda q: (
                    q.get("form") == "numeric_options",
                    digest([seed, q["id"]]),
                )
            )
            kept.append(eligible[0])
            excluded.extend(
                {"id": q["id"], "family": fid, "reason": "同候选题族已有代表题"}
                for q in eligible[1:]
            )

    files, allocated = {}, []

    def save(name, records):
        if records:
            n = write_rows(out / name, records)
            files[name] = {
                "rows": n,
                "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest(),
            }

    def allocate(name, split, records):
        batch = [dict(q, split=split) for q in records]
        validate(batch, {split})
        save(name, batch)
        allocated.extend(
            {
                "id": q["id"],
                "family": q["family"],
                "split": split,
                "file": name,
                "topic": q["topic"],
            }
            for q in batch
        )

    for stage, slug in STAGES.items():
        cmm = [q for q in kept if q["stage"] == stage and q["source"] == "cmm"]
        for role, target in (
            ("student_calibration", 10),
            ("placement", 30),
            ("dev", 30),
            ("train", None),
        ):
            mixed = mixed_order(cmm, ("grade", "form", "topic"), f"{seed}/{role}")
            if role == "dev" and stage == "高中":
                mixed.sort(key=lambda q: q["topic"] not in {"函数", "数列"})
            batch = mixed[:target]
            allocate(f"{role}/{slug}.jsonl", role, batch)
            if role == "train" and stage == "高中":
                focused = [
                    dict(q, split=role) for q in batch if q["topic"] in {"函数", "数列"}
                ]
                save(
                    "shortlists/high_functions_sequences.jsonl",
                    mixed_order(focused, ("topic", "form"), seed),
                )
            cmm = mixed[len(batch) :]
        ext = [q for q in kept if q["stage"] == stage and q.get("external")]
        ordered = mixed_order(ext, ("topic", "form", "grade"), seed)
        if stage == "高中":
            choices = [q for q in ordered if q["topic"] in {"函数", "数列"}]
        else:
            choices = ordered
        selected = choices[:60]
        allocate(f"test/{slug}.jsonl", "test", selected)
        used = {q["id"] for q in selected}
        save(
            f"external_reserve/{slug}.jsonl",
            [q for q in ordered if q["id"] not in used],
        )
    save("allocation.jsonl", allocated)
    save("audit/excluded.jsonl", excluded)
    save("audit/family_matches.jsonl", matches)
    save(
        "smoke/bigmath8.jsonl",
        list(prepare_bigmath(raw / "bigmath/train-00000-of-00001.parquet", index)),
    )
    moments = list(rows(raw / "tutormoments/moments.jsonl"))
    selected, convs = [], set()
    for dimension in ("scaffolding", "rigor"):
        count = 0
        for m in sorted(moments, key=lambda m: digest([seed, m["id"]])):
            conv = m["provenance"]["conv_id"]
            if m["dimension"] == dimension and conv not in convs:
                convs.add(conv)
                selected.append(m)
                count += 1
                if count == 40:
                    break
        if count != 40:
            raise ValueError(f"Missing independent conversations for {dimension}")
    save("external_behavior/tutormoments80.jsonl", selected)
    if len({r["family"] for r in allocated}) != len(allocated):
        raise ValueError("Overlapping family allocation")
    summary = {
        "seed": seed,
        "sources_lock_sha256": hashlib.sha256(
            (root / "sources.lock.json").read_bytes()
        ).hexdigest(),
        "candidate_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "input_by_source": dict(Counter(q["source"] for q in items)),
        "exclusions": dict(Counter(q["reason"] for q in excluded)),
        "files": files,
    }
    (out / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        prepare(args.data, args.index, stage, args.seed)
        stage.rename(args.out)
