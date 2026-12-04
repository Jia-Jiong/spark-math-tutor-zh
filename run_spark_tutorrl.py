"""Start one published TutorRL training arm on a Linux four-GPU host."""

import argparse
import hashlib
import json
from itertools import islice
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import tempfile
from urllib.request import urlopen
from urllib.error import URLError

from tutorrl_zh_data import (
    BANK_NAME,
    DATA,
    ROOT,
    TRAIN_SIZE,
    STUDENT,
    file_hash,
    screen_settings,
)
from spark_tutor.io import rows, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["spark_grpo_zero", "spark_tutorrl"])
    parser.add_argument(
        "--screen-dir",
        type=Path,
        help="Completed bilingual eight-attempt screening directory",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="One update in a separate output directory"
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    from huggingface_hub import snapshot_download

    env = os.environ.copy()
    rollout_python = Path(env["TUTORRL_ROLLOUT_PYTHON"])
    if not rollout_python.is_absolute() or not os.access(rollout_python, os.X_OK):
        parser.error(
            "TUTORRL_ROLLOUT_PYTHON must point to the executable in the Spark vLLM environment"
        )
    env["PYTHONHASHSEED"] = "42"
    train_dir = Path(
        env.get("TUTORRL_ZH_TRAIN_DIR", DATA / BANK_NAME / "train")
    ).resolve()
    smoke_data = None
    if args.screen_dir:
        from fullscreen.bank import lock
        from fullscreen.inference import model_spec

        screen_dir = args.screen_dir.resolve()
        result = json.loads((screen_dir / "complete.json").read_text())
        protocol = json.loads((screen_dir / "protocol.json").read_text())
        frozen = lock()
        screened = screen_dir / "train_10000.jsonl"
        if "test_500.jsonl" in result["files"]:
            from tutor_eval.data import split as validated_split

            validated_split(screen_dir)
        elif (
            not result["complete"]
            or result["train"] < 1
            or result["screened"] != frozen["count"]
            or protocol["bank"] != frozen["bank_sha256"]
            or protocol["samples"] != {"student": 8, "spark": 1}
            or protocol["revisions"]
            != {r: model_spec(r)["revision"] for r in ("student", "spark")}
            or file_hash(screened) != result["files"]["train_10000.jsonl"]
        ):
            parser.error(
                "The bilingual training export does not match the completed screening run"
            )
        smoke_data = tempfile.TemporaryDirectory(prefix="spark-screened-train-")
        train_dir = Path(smoke_data.name)
        if args.smoke:
            write_rows(train_dir / "train.jsonl", list(islice(rows(screened), 16)))
        else:
            (train_dir / "train.jsonl").symlink_to(screened)
    elif args.smoke:
        smoke_data = tempfile.TemporaryDirectory(prefix="spark-tutorrl-smoke-")
        train_dir = Path(smoke_data.name)
        sample = list(islice(rows(DATA / BANK_NAME / "candidates.jsonl"), 16))
        if len(sample) != 16:
            parser.error("Smoke test requires 16 static candidate families")
        write_rows(train_dir / "train.jsonl", sample)
    if not (train_dir / "train.jsonl").is_file():
        parser.error(f"The screened train file is missing in {train_dir}")
    revisions = json.loads((ROOT / "config/spark/revisions.json").read_text())
    if not args.smoke and not args.screen_dir:
        registry = json.loads((train_dir.parent / "splits.json").read_text())
        split = registry["splits"]["train"]
        bank = json.loads((train_dir.parent / "manifest.json").read_text())
        expected = screen_settings(
            bank["candidates_sha256"], STUDENT, revisions[STUDENT]
        )
        fast_settings = screen_settings(
            bank["candidates_sha256"], STUDENT, revisions[STUDENT], fast=True
        )
        if registry["screen_settings"] not in (expected, fast_settings):
            parser.error(
                "The registered screening run uses a different student, bank, prompt or decoding setup"
            )
        if (
            split["count"] != TRAIN_SIZE
            or file_hash(train_dir / "train.jsonl") != split["sha256"]
        ):
            parser.error(
                "Training file differs from the registered 10,000-family split"
            )
    env["TUTORRL_ZH_TRAIN_DIR"] = str(train_dir)
    student = json.loads((ROOT / "config/spark/evaluation.json").read_text())["student"]
    student_override = env.pop("SPARK_STUDENT", None)
    model_root = Path(env.get("MODEL_ROOT", Path("/data") / Path.home().name / "luobo_spark/models"))
    local_student = model_root / student.split("/")[-1]
    explicit_path = student_override and student_override != student
    if explicit_path:
        local_student = Path(student_override).expanduser()
    if explicit_path or local_student.is_dir():
        config = local_student / "config.json"
        if not config.is_file():
            parser.error(f"SPARK_STUDENT must identify {student} or its local checkpoint: {config}")
        raw = config.read_bytes()
        # Git blob ID of config.json in the frozen Qwen3.5-2B snapshot.
        config_id = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if config_id != "d30a15be1bbfd610f58ad80f1fbeb6778f58a80f":
            parser.error(f"Student config at {local_student} differs from the pinned {student}")
        env["SPARK_STUDENT"] = str(local_student.resolve())
    for key, model in [
        ("SPARK_TEACHER", "XHToken/Spark-X2.6-4B"),
        ("SPARK_STUDENT", student),
    ]:
        if key not in env:
            env[key] = snapshot_download(
                model, revision=revisions[model], local_files_only=True
            )
    if args.arm == "spark_tutorrl":
        from src.utils.training_judge import REPO, resolve

        judge = resolve(env.get("SPARK_TRAIN_JUDGE"), model_root, revisions[REPO], snapshot_download)
        env["SPARK_TRAIN_JUDGE"] = str(judge)
        judge_python = env.get("SPARK_TRAIN_JUDGE_PYTHON", str(rollout_python))
        if not Path(judge_python).is_absolute() or not os.access(judge_python, os.X_OK):
            parser.error("SPARK_TRAIN_JUDGE_PYTHON must point to an executable vLLM interpreter")
        env["SPARK_TRAIN_JUDGE_PYTHON"] = judge_python
        preflight = subprocess.run(
            [judge_python, "-m", "src.utils.training_judge", str(judge)],
            check=True, stdout=subprocess.PIPE, text=True, env=env,
        )
        packages = json.loads(preflight.stdout.strip().splitlines()[-1])
        meta = {"repo": REPO, "revision": revisions[REPO], "local_path": str(judge),
                "packages": packages,
                "enable_thinking": False, "vllm_python": judge_python,
                "tensor_parallel_size": 4, "votes": {"leak": "any of 2", "style": "both of 2"}}
        tag = ("smoke-" if args.smoke else "") + args.arm
        record = ROOT / "checkpoints" / tag / "training-judge.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        if record.exists() and json.loads(record.read_text()) != meta:
            parser.error("Cannot resume a run with a different training judge")
        if not record.exists():
            with tempfile.NamedTemporaryFile(mode="w", dir=record.parent, delete=False) as tmp:
                json.dump(meta, tmp, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, record)
    offline = env.get("SPARK_OFFLINE_C_ARCHIVE")
    if offline and (args.arm != "spark_grpo_zero" or args.smoke):
        parser.error("Classroom replay is only available for formal B")
    if not offline:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 8005))
    common = ["--config-name", args.arm]
    if args.smoke:
        common.extend(
            ["++train.max_steps=1", f"logging.save_dir=checkpoints/smoke-{args.arm}"]
        )
    if env.get("SPARK_FORMAL_RESUME"):
        common.append("logging.save_steps=2")
    classroom_env = dict(env, CUDA_VISIBLE_DEVICES=env.get("SPARK_CLASSROOM_GPUS", env.get("CUDA_VISIBLE_DEVICES", "")))
    # Variable-length GRPO microbatches can fragment the trainer's allocator.
    # vLLM sleep mode uses its own CUDA memory pool in the separate classroom.
    if env.get("SPARK_FORMAL_RESUME") == "1" and int(env.get("SPARK_TRAIN_MEMORY_LEVEL", "0")) > 0:
        options = [opt for opt in env.get("PYTORCH_CUDA_ALLOC_CONF", "").split(",")
                   if opt and not opt.startswith("expandable_segments:")]
        env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join([*options, "expandable_segments:True"])
    server = None
    try:
        if not offline:
            server = subprocess.Popen(
                [sys.executable, "vllm_server.py", *common], start_new_session=True, env=classroom_env
            )
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Classroom server exited with {server.returncode}")
                try:
                    with urlopen("http://localhost:8005/docs", timeout=2):
                        break
                except (OSError, URLError):
                    time.sleep(2)
            else:
                raise TimeoutError("Classroom server did not start within ten minutes")
        subprocess.run(
            [
                sys.executable, "-m", "accelerate.commands.launch",
                "--config_file",
                "config/deepspeed/zero3_4GPU.yaml",
                "train_rl.py",
                *common,
            ],
            check=True,
            env=env,
        )
    finally:
        if server is not None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            server.wait()
        if smoke_data:
            smoke_data.cleanup()


if __name__ == "__main__":
    main()
