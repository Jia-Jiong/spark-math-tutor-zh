"""Publish rank-zero GRPO metrics while keeping the trainer independent of cloud login."""
import argparse
import json
import math
import os
import re
from pathlib import Path
import time

from swanlab import sdk
import swanlab


def records(checkpoint_dir, after):
    history = {}
    for path in sorted((checkpoint_dir / "curve").glob("*.json")):
        step = int(path.stem)
        if step > after:
            history[step] = json.loads(path.read_text())
    # The very first process may already have imported Trainer when the tracker was installed.
    checkpoints = [p.parent for p in checkpoint_dir.glob("checkpoint-*/.complete")]
    if checkpoints:
        newest = max(checkpoints, key=lambda p: int(p.name[11:]))
        try:
            state = json.loads((newest / "trainer_state.json").read_text())
        except FileNotFoundError:
            return history
        for row in state["log_history"]:
            if "loss" in row and row["step"] > after:
                history[row["step"]] = row
    return history


class ClassroomLog:
    """Follow completed, timed teacher/student turns before an optimizer update exists."""
    def __init__(self, path, arm):
        self.path = path
        self.arm = arm
        self.offset = 0
        self.selected = False
        self.role = None

    def read(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                text = line.decode("utf-8", errors="replace")
                start = re.search(r"(?:night|day) START (\w+) training=", text)
                if start:
                    self.selected = start[1] == self.arm
                    self.role = None
                if not self.selected:
                    continue
                turn = re.search(r"Executing turn (\d+): (Teacher|Student)", text)
                if turn:
                    self.role = turn[2].lower()
                duration = re.search(r"\[src.classroom\].*Took ([0-9.]+) seconds", text)
                if duration and self.role:
                    yield self.role, float(duration[1])
                    self.role = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["spark_tutorrl", "spark_grpo_zero"])
    args = parser.parse_args()
    code = Path(__file__).resolve().parents[1]
    ckpt = code / "checkpoints" / args.arm
    manifest = ckpt / "evaluated-train.sha256"
    print(f"Waiting for {args.arm} to start", flush=True)
    while not manifest.exists():
        time.sleep(10)
    print("Waiting for server SwanLab login", flush=True)
    while not sdk.cmd_utils.get_nrc_path(save="root").is_file() and not os.getenv("SWANLAB_API_KEY"):
        time.sleep(10)
    group = "C" if args.arm == "spark_tutorrl" else "B"
    split = manifest.read_text().strip()
    # Each formal run directory owns its identity, even if a later experiment reuses the split.
    logdir = code.parent / "swanlog"
    logdir.mkdir(exist_ok=True)
    id_file = logdir / (args.arm + ".id")
    if not id_file.exists():
        import uuid
        id_file.write_text(uuid.uuid4().hex[:16])
    run = swanlab.init(
        workspace="Jia-Jiong", project="TutorSpark", name=group + "-" + args.arm,
        id=id_file.read_text().strip(), resume="allow", mode="online", on_online_error="raise",
        log_dir=str(logdir), job_type="GRPO",
        config=dict(arm=group, teacher="Spark-X2.6-4B", student="Qwen3.5-2B",
                    judge="Qwen2.5-14B-Instruct-AWQ", train_sha256=split,
                    problems_per_batch=16, rollouts_per_problem=8, max_steps=300,
                    rejection_penalty=0.75 if group == "C" else 0.0),
    )
    # Replay durable step-numbered records on a reconnect; the SDK deduplicates resumed steps.
    last = 0
    logs = [ClassroomLog(code.parent / "logs" / name, args.arm) for name in ("night.log", "day.log")]
    turns = {"teacher": 0, "student": 0}
    while True:
        for log in logs:
            for role, seconds in log.read():
                turns[role] += 1
                run.log({f"classroom/{role}_turn_seconds": seconds}, step=turns[role])
        for step, row in sorted(records(ckpt, last).items()):
            metrics = {k: v for k, v in row.items()
                       if k != "step" and isinstance(v, (int, float)) and math.isfinite(v)}
            if metrics:
                run.log(metrics, step=step)
            last = step
        if (ckpt / "evaluated-training.json").is_file() and last >= 300:
            swanlab.finish()
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
