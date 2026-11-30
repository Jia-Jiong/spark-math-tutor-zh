import hashlib
import json
import os
import tempfile
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def seed_for(seed, *parts):
    return int(digest([seed, *parts])[:8], 16) % (2**31 - 1)


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            if raw.strip():
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line}: expected JSON object")
                yield value


def write_rows(path, records):
    """Publish a complete immutable JSONL file; an interrupted run leaves no partial output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as f:
        temp = Path(f.name)
        try:
            count = 0
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            if not count:
                raise ValueError("No rows to publish")
            f.flush()
            os.fsync(f.fileno())
            os.link(temp, path)
            return count
        finally:
            temp.unlink(missing_ok=True)


def require_text(record, *fields):
    for key in fields:
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing text field {key!r} in {record.get('id')!r}")


def validate(records, purpose, *, states=False):
    if not records:
        raise ValueError("Empty input")
    seen = set()
    family_questions = {}
    for row in records:
        require_text(row, "id", "family", "question", "answer", "split")
        if row["split"] not in purpose:
            raise ValueError(
                f"Unexpected split {row['split']!r}; allowed: {sorted(purpose)}"
            )
        key = row["state_id"] if states else row["id"]
        if key in seen:
            raise ValueError(f"Duplicate record {key}")
        seen.add(key)
        if states:
            require_text(row, "draft", "step", "state_id", "kind")
            if row["kind"] not in {"stuck", "progress"}:
                raise ValueError(f"Invalid draft kind: {row['kind']}")
            family_questions.setdefault(row["family"], set()).add(row["id"])
    if any(len(q) != 1 for q in family_questions.values()):
        raise ValueError("Use one representative question per family")
