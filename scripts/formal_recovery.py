"""Bound systemd retries by durable GRPO progress and keep the latest failure on disk."""
import fcntl
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


MAX_RETRIES = 2


def bind_run(run, code):
    """Seal executable training/evaluation sources before creating any formal results."""
    signature = hashlib.sha256()
    patterns = ("train_rl.py", "run_spark_tutorrl.py", "vllm_server.py", "src/classroom.py",
                "src/grpo/**/*.py", "src/utils/**/*.py", "src/vllm/**/*.py", "config/train_rl_model.py",
                "config/train_rl/*.yaml", "config/deepspeed/zero3_4GPU.yaml", "config/spark/evaluation.json",
                "config/spark/teacher_benchmarks.json", "config/spark/revisions.json", "prompt_templates/en/*.txt",
                "prompt_templates/zh/*.txt", "tutor_eval/**/*.py", "fullscreen/scoring.py", "spark_tutor/data.py")
    sources = sorted({path for pattern in patterns for path in code.glob(pattern) if path.is_file()})
    if not sources or not (code / "train_rl.py").is_file():
        raise ValueError(f"Missing CAB training sources in {code}")
    for path in sources:
        signature.update(str(path.relative_to(code)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    expected = dict(protocol="cab-bilingual-fixed-policy-replay-v1", source_sha256=signature.hexdigest())
    marker = run / "cab-protocol.json"
    with (run / ".cab-protocol.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            if json.loads(marker.read_text()) != expected:
                raise ValueError(f"CAB algorithm or evaluation code changed in {run}; use a fresh sibling run/code checkout")
            return
        result_dirs = [code / "checkpoints" / arm for arm in ("spark_tutorrl", "spark_grpo_zero", "base")]
        result_dirs += [run / "tutor-evaluation", run / "swanlog"]
        if any(run.glob("*.finished")) or any(p.is_dir() and any(p.iterdir()) for p in result_dirs):
            raise ValueError(f"Older unversioned CAB artifacts in {run}; keep them and start in a fresh sibling run/code checkout")
        with NamedTemporaryFile("w", dir=run, delete=False) as stream:
            json.dump(expected, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            staging = stream.name
        os.replace(staging, marker)


def position(run, code):
    for arm in ("spark_tutorrl", "base", "spark_grpo_zero"):
        marker = "offline-b" if arm == "spark_grpo_zero" else arm
        if (run / (marker + ".finished")).exists():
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
    if command == "bind":
        try:
            bind_run(run, code)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0
    state = run / "recovery.json"
    if command == "reset":
        state.unlink(missing_ok=True)
        return 0
    data = json.loads(state.read_text()) if state.exists() else {}
    point = position(run, code)
    same = data.get("position") == point
    failures = data.get("failures", 0) if same else 0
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
                 position=point, failures=failures, cuda_out_of_memory=oom,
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
