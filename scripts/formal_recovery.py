"""Bound systemd retries by durable GRPO progress and keep the latest failure on disk."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


MAX_RETRIES = 2


def position(run, code):
    for arm in ("spark_tutorrl", "spark_grpo_zero", "base"):
        if (run / (arm + ".finished")).exists():
            continue
        root = code / "checkpoints" / arm
        if arm == "base" or (root / "evaluated-training.json").exists():
            return [arm, "evaluation"]
        steps = [int(p.parent.name[11:]) for p in root.glob("checkpoint-*/.complete")
                 if p.parent.name[11:].isdigit()]
        return [arm, "training", max(steps, default=0)]
    return ["finished"]


def last_failure(log):
    if not log.is_file():
        return "No formal log available", False
    with log.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, os.SEEK_END) - 256 * 1024))
        lines = stream.read().decode(errors="replace").rsplit(" four START ", 1)[-1].splitlines()
    errors = [line.strip() for line in lines if "Error:" in line or "Exception:" in line]
    oom = [line for line in errors if "outofmemory" in line.lower() or "out of memory" in line.lower()]
    return (oom or errors or lines or ["No error text available"])[-1][:500], bool(oom)


def main(command, run, code):
    state = run / "recovery.json"
    if command == "reset":
        state.unlink(missing_ok=True)
        return 0
    data = json.loads(state.read_text()) if state.exists() else {}
    point = position(run, code)
    same = data.get("position") == point
    failures = data.get("failures", 0) if same else 0
    level = data.get("oom_level", 0) if same else 0
    if command == "level":
        print(level)
        return 0
    if command == "allow":
        if failures > MAX_RETRIES:
            print("Automatic retries exhausted at", point, flush=True)
            return 1
        return 0
    if command != "record":
        raise ValueError(command)
    result = os.environ.get("SERVICE_RESULT", "")
    if result in ("success", "exec-condition", "skip-condition", ""):
        return 0
    # A refused ExecCondition is not an additional failed training attempt.
    if failures > MAX_RETRIES:
        return 0
    reason, oom = last_failure(run / "logs" / "four.log")
    failures += 1
    event = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                 position=point, failures=failures, oom_level=min(2, level + int(oom)),
                 result=result, exit_status=os.environ.get("EXIT_STATUS"), reason=reason,
                 will_retry=failures <= MAX_RETRIES and point != ["finished"])
    entry = json.dumps(event, ensure_ascii=False)
    with NamedTemporaryFile("w", dir=run, delete=False) as stream:
        stream.write(entry + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        temp = stream.name
    os.replace(temp, state)
    with (run / "logs" / "recovery.jsonl").open("a") as stream:
        print(entry, file=stream, flush=True)
    print(entry, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])))
