import hashlib
import json
import re
import unicodedata
from fractions import Fraction
from pathlib import Path

from .io import rows, validate


def scalar(text):
    text = unicodedata.normalize("NFKC", str(text)).strip().replace("−", "-")
    text = re.sub(r"^(?:【答案】|答案\s*:)\s*", "", text, count=1)
    if text.startswith("$") and text.endswith("$") and text.count("$") == 2:
        text = text[1:-1].strip()
    latex = re.fullmatch(
        r"([+-]?)\\(?:d?frac|tfrac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([1-9]\d*)\s*\}", text
    )
    if latex:
        return (-1 if latex[1] == "-" else 1) * Fraction(int(latex[2]), int(latex[3]))
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text):
        return Fraction(text)
    ratio = re.fullmatch(r"([+-]?\d+)\s*/\s*([1-9]\d*)", text)
    return Fraction(int(ratio[1]), int(ratio[2])) if ratio else None


def prepare_cmm(path, index):
    manifest = json.loads(Path(index).read_text())
    base = manifest["cmm_numeric_candidates"]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != base["input_sha256"]:
        raise ValueError("CMM input does not match the registered SHA256")
    wanted = {}
    groups = {
        "plain": base["by_stage"],
        **manifest["cmm_supplemental_candidates"]["by_source_type"],
    }
    for form, stages in groups.items():
        for stage, group in stages.items():
            for number in group["source_ids"]:
                if number in wanted:
                    raise ValueError(f"Duplicate candidate {number}")
                wanted[number] = (stage, form)
    for source in rows(path):
        key = str(source["id"])
        if key not in wanted:
            continue
        stage, form = wanted.pop(key)
        answer = str(source["answer"]).strip()
        options = str(source.get("options") or "").strip()
        if form == "numeric_options":
            match = re.search(
                r"^[^\S\n]*" + re.escape(answer) + r"[.、．][^\S\n]*(.+)$",
                options,
                re.M,
            )
            if not match:
                raise ValueError(f"Cannot map option for {key}")
            answer = match[1]
        number = scalar(answer)
        if number is None:
            raise ValueError(f"Cannot normalize candidate {key}: {answer!r}")
        if options in {"[]", "null", "None"}:
            options = ""
        yield {
            "id": f"cmm:{key}",
            "split": "unassigned",
            "stage": stage,
            "grade": source["level"],
            "source_topic": source.get("subject", ""),
            "form": form,
            "question": (source["question"].strip() + "\n" + options).strip(),
            "answer": str(number),
            "solution": str(source["analysis"]),
        }
    if wanted:
        raise ValueError(f"Missing {len(wanted)} registered candidates")


def prepare_bigmath(path, index):
    specs = json.loads(Path(index).read_text())["big_math_smoke"]["items"]
    spec_by_row = {item["train_row_idx_0based"]: item for item in specs}
    if Path(path).suffix == ".parquet":
        import pyarrow.parquet as pq

        source = (
            r
            for batch in pq.ParquetFile(path).iter_batches()
            for r in batch.to_pylist()
        )
    else:
        source = rows(path)
    for idx, item in enumerate(source):
        spec = spec_by_row.pop(idx, None)
        if spec is None:
            continue
        problem = item["problem"]
        if hashlib.sha256(problem.encode()).hexdigest() != spec["problem_sha256"]:
            raise ValueError(f"Incorrect Big-Math split or revision at row {idx}")
        key = f"bigmath:{idx}"
        yield {
            "id": key,
            "family": key,
            "split": "smoke",
            "question": problem,
            "answer": str(item["answer"]),
            "solution": "",
            "stage": "smoke",
            "suggested_step": spec["private_step_candidate_zh"],
        }
        if not spec_by_row:
            return
    raise ValueError("Incomplete Big-Math train file")


def assign(pool, manifest, split):
    facts = {}
    for r in rows(pool):
        if r["id"] in facts:
            raise ValueError(f"Duplicate ID in candidate pool: {r['id']}")
        facts[r["id"]] = r
    families, texts, seen, selected = {}, {}, set(), []
    for entry in rows(manifest):
        item = facts[entry["id"]]
        group, role = entry["family"], entry["split"]
        if item.get("external") and role != "test":
            raise ValueError("External benchmark questions are reserved for test")
        if role not in {"train", "dev", "placement", "student_calibration", "test"}:
            raise ValueError(f"Unknown allocation: {role}")
        text = re.sub(r"[\s$]", "", item["question"])
        if (
            entry["id"] in seen
            or families.setdefault(group, role) != role
            or texts.setdefault(text, group) != group
        ):
            raise ValueError(f"Duplicate or conflicting allocation: {entry}")
        seen.add(entry["id"])
        if role == split:
            selected.append({**item, "family": group, "split": split})
            if "topic" in entry:
                selected[-1]["topic"] = entry["topic"]
    validate(selected, {split})
    if len({r["family"] for r in selected}) != len(selected):
        raise ValueError("Select one representative question per family")
    return selected


def prepare_external(path, source):
    """Register raw external questions for review before the shared family allocation."""
    if source == "gaokao":
        items = json.loads(Path(path).read_text())["example"]
    else:
        # CMATH is JSONL. CJEval mirrors exist as JSONL and as a JSON array.
        with open(path, encoding="utf-8-sig") as stream:
            is_array = stream.read(256).lstrip().startswith("[")
        items = (
            json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if is_array
            else rows(path)
        )
    for i, row in enumerate(items):
        if source == "gaokao":
            question, answer = row["question"], row["answer"]
            stage, solution = "高中", row.get("analysis") or answer
            metadata = {
                k: row[k] for k in ("index", "year", "category", "score") if k in row
            }
            metadata["form"] = "解答题"
        elif source == "cjeval":
            question, answer = row["ques_content"], row["ques_answer"]
            if isinstance(answer, list):
                answer = "\n".join(str(x) for x in answer)
            stage, solution = "初中", row.get("ques_analyze", "")
            metadata = {
                "form": row.get("ques_type", ""),
                "source_difficulty": row.get("ques_difficulty", ""),
                "source_topics": row.get("ques_knowledges", []),
            }
        else:
            if int(row["grade"]) not in (4, 5, 6):
                continue
            question, answer = row["question"], str(row["golden"])
            stage, solution = "小学高年级", ""
            metadata = {
                k: row[k] for k in ("grade", "reasoning_step", "num_digits") if k in row
            }
            metadata["form"] = "应用题"
        yield {
            **metadata,
            "id": f"{source}:{Path(path).stem}:{i}",
            "split": "unassigned",
            "external": True,
            "stage": stage,
            "question": question,
            "answer": answer,
            "solution": solution,
        }
