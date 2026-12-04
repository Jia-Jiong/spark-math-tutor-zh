"""Publish rank-zero GRPO metrics while keeping the trainer independent of cloud login."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
import re
from pathlib import Path
import time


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
        self.first_start = None
        self.active_from = None
        self.selected = False
        self.role = None
        self.replica_counts = {}
        self.batch_start = None
        self.used_cache = False
        self.updates = set()
        self.step_peaks = {}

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
                start = re.search(r"(?:night|day|four) START (\w+) training=", text)
                if start:
                    self.selected = start[1] == self.arm
                    self.role = None
                    self.batch_start = None
                    self.step_peaks.clear()
                    if self.selected:
                        self.active_from = datetime.fromisoformat(text.split()[0]).timestamp()
                        if self.first_start is None:
                            self.first_start = self.active_from
                if " FINISHED " + self.arm in text:
                    self.selected = False
                if not self.selected:
                    continue
                if self.arm == "spark_tutorrl" and "| rank:0 |" in text and "| Generating completions for " in text:
                    now = datetime.strptime(text[:23], "%Y-%m-%d %H:%M:%S,%f")
                    if self.batch_start is not None and not self.used_cache and len(self.updates) == 2:
                        yield "batch", {"classroom/fresh_batch_seconds": (now - self.batch_start).total_seconds()}
                    self.batch_start = now
                    self.used_cache = False
                    self.updates.clear()
                if "Replayed classroom call " in text:
                    self.used_cache = True
                if update := re.search(r"Spark optimizer step=(\d+) engine_step=\d+ rank=0 overflow=False", text):
                    self.updates.add(int(update[1]))
                if self.path.stem == "four" and "peak_allocated_MiB=" in text:
                    peak = re.search(
                        r"Spark optimizer step=(\d+) engine_step=\d+ rank=([0-3]) overflow=\S+ "
                        r"peak_allocated_MiB=(\d+) peak_reserved_MiB=(\d+)", text)
                    if peak:
                        step, rank, allocated, reserved = map(int, peak.groups())
                        peaks = self.step_peaks.setdefault(step, {})
                        peaks[rank] = (allocated, reserved)
                        if len(peaks) == 4:
                            yield step, {
                                "optimizer/peak_allocated_max_mib": max(a for a, _ in peaks.values()),
                                "optimizer/peak_reserved_max_mib": max(r for _, r in peaks.values()),
                            }
                            del self.step_peaks[step]
                turn = re.search(r"Executing turn (\d+): (Teacher|Student)", text)
                if turn:
                    self.role = turn[2].lower()
                    self.replica_counts.clear()
                elif "[src.classroom]" in text:
                    if "==========Sampling solutions==========" in text:
                        self.role = "post_answers"
                    elif "==========Running judges==========" in text:
                        self.role = "judge"
                    elif "==========Computing Rewards==========" in text:
                        self.role = None
                replica = re.search(r"Spark teacher GPUs ([0-9,]+) trajectories=(\d+) generated_tokens=(\d+)", text)
                if replica and self.role == "teacher":
                    self.replica_counts[replica[1]] = (int(replica[2]), int(replica[3]))
                duration = re.search(r"\[src.classroom\].*Took ([0-9.]+) seconds", text)
                if duration and self.role:
                    seconds = float(duration[1])
                    suffix = "turn_seconds" if self.role in ("teacher", "student") else "seconds"
                    metrics = {f"classroom/{self.role}_{suffix}": seconds}
                    # Use the full wall clock, including wake and transfer, for the two concurrent workers.
                    if self.role == "teacher" and set(self.replica_counts) == {"0,1", "2,3"} and seconds > 0:
                        trajectories = sum(count for count, _ in self.replica_counts.values())
                        tokens = sum(tokens for _, tokens in self.replica_counts.values())
                        metrics.update({"classroom/teacher_trajectories": trajectories,
                                        "classroom/teacher_generated_tokens": tokens,
                                        "classroom/teacher_tokens_per_second": tokens / seconds})
                    yield self.role, metrics
                    self.role = None


def latest_gpus(log):
    """Read the last complete device sweep without rescanning a growing file."""
    count = 8 if log.path.stem == "night" else 4
    path = log.path.with_name(f"gpu-{log.path.stem}-5s.csv")
    if not path.exists() or not log.selected:
        return None
    with path.open("rb") as f:
        end = f.seek(0, os.SEEK_END)
        f.seek(max(0, end - 4096))
        lines = f.read().decode().splitlines()
    batch = []
    latest = None
    for row in csv.reader(lines, skipinitialspace=True):
        if len(row) != 5 or not row[1].isdigit():
            continue
        index = int(row[1])
        if index == 0:
            batch = []
        if index != len(batch):
            continue
        try:
            timestamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            utilization, used_mib = float(row[2]), float(row[3])
            if not (0 <= utilization <= 100 and math.isfinite(used_mib) and used_mib >= 0):
                raise ValueError("Invalid GPU counters")
            if batch and not 0 <= timestamp - batch[0][0] < 5:
                batch = []
                continue
            batch.append((timestamp, utilization, used_mib))
        except ValueError:
            batch = []
            continue
        if len(batch) == count and batch[0][0] >= log.active_from and 0 <= time.time() - timestamp < 30:
            metrics = {f"gpu/util_{i}_pct": util for i, (_, util, _) in enumerate(batch)}
            metrics.update({f"gpu/memory_used_{i}_mib": used for i, (_, _, used) in enumerate(batch)})
            metrics["gpu/allocated_mean_pct"] = sum(util for _, util, _ in batch) / count
            latest = (timestamp, metrics)
    return latest


def main():
    from swanlab import sdk
    import swanlab

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["spark_tutorrl", "spark_grpo_zero"])
    args = parser.parse_args()
    code = Path(__file__).resolve().parents[1]
    ckpt = code / "checkpoints" / args.arm
    manifest = ckpt / "evaluated-train.sha256"
    print(f"Waiting for {args.arm} to start", flush=True)
    while not manifest.exists() or (args.arm == "spark_tutorrl" and not (ckpt / "training-judge.json").is_file()):
        time.sleep(10)
    print("Waiting for server SwanLab login", flush=True)
    while not sdk.cmd_utils.get_nrc_path(save="root").is_file() and not os.getenv("SWANLAB_API_KEY"):
        time.sleep(10)
    group = "C" if args.arm == "spark_tutorrl" else "B"
    offline = group == "B"
    split = manifest.read_text().strip()
    # Each formal run directory owns its identity, even if a later experiment reuses the split.
    logdir = code.parent / "swanlog"
    logdir.mkdir(exist_ok=True)
    id_file = logdir / (args.arm + ".id")
    if not id_file.exists():
        import uuid
        id_file.write_text(uuid.uuid4().hex[:16])
    run = swanlab.init(
        workspace="Jia-Jiong", project="TutorSpark", name="bilingual-v2-" + group + ("-offline-C-replay" if offline else "-" + args.arm),
        id=id_file.read_text().strip(), resume="allow", mode="online", on_online_error="raise",
        log_dir=str(logdir), job_type="GRPO",
        config=dict(arm=group, teacher="Spark-X2.6-4B", student="Qwen3.5-2B",
                    judge="none" if group == "B" else json.loads((manifest.parent / "training-judge.json").read_text())["repo"], train_sha256=split,
                    classroom_source="cached-C" if offline else "online",
                    problems_per_batch=16, rollouts_per_problem=8, post_answers_per_classroom=8, max_steps=300,
                    rejection_penalty=0.75 if group == "C" else 0.0),
    )
    # Replay durable step-numbered records on a reconnect; the SDK deduplicates resumed steps.
    last = 0
    logs = [ClassroomLog(code.parent / "logs" / name, args.arm) for name in ("night.log", "day.log", "four.log")]
    last_gpu_time = 0
    turns = dict.fromkeys(("teacher", "student", "post_answers", "judge", "batch"), 0)
    while True:
        for log in logs:
            for series, metrics in log.read():
                if isinstance(series, int):
                    run.log(metrics, step=series)
                else:
                    turns[series] += 1
                    run.log(metrics, step=turns[series])
        first = min((log.first_start for log in logs if log.first_start is not None), default=None)
        for log in logs:
            sample = latest_gpus(log)
            if sample and sample[0] > last_gpu_time and first is not None:
                last_gpu_time, metrics = sample
                run.log(metrics, step=int(last_gpu_time - first))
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
