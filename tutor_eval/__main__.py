import argparse
import getpass
import json
import os
import sys
from contextlib import ExitStack, nullcontext
from functools import cache as remember
from pathlib import Path

from fullscreen.bank import digest
from fullscreen.inference import model_spec, weights

from .data import DEFAULT_EXTERNAL, ROOT, external, split
from .generate import CFG, collect, protocol
from .io import ARMS
from .judge import compare, grade, report_abc
from .service import Endpoint, TeacherReplicas, checkpoint_id, serve


def device(role):
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    index = 1 if role == "student" else 0
    if len(assigned) <= index or not assigned[index]:
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to allocated GPU IDs (two distinct IDs for collection)"
        )
    if role == "student" and assigned[0] == assigned[1]:
        raise ValueError("Teacher and student must use different allocated devices")
    return assigned[index]


def collection_devices():
    # The second allocated card always owns the frozen student. Use at most the
    # four requested devices and keep each complete Spark replica on a single card.
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[:4]
    if len(assigned) < 2 or not all(assigned) or len(set(assigned)) != len(assigned):
        raise ValueError("Collection requires distinct, explicitly allocated GPU IDs")
    return [assigned[0], *assigned[2:]], assigned[1]


def main():
    parser = argparse.ArgumentParser(
        description="Spark live tutoring and portable two-judge evaluation"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    gen = sub.add_parser("collect")
    gen.add_argument("arm", choices=ARMS)
    gen.add_argument("--screen-dir", type=Path, required=True)
    gen.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL)
    gen.add_argument("--checkpoint", type=Path)
    gen.add_argument(
        "--teacher-benchmarks", type=Path, help="Prepared English benchmark directory"
    )
    prepare = sub.add_parser("prepare-benchmarks")
    prepare.add_argument("--assets", type=Path, required=True)
    rewards = sub.add_parser("score-mathtutorbench")
    rewards.add_argument("bundle", type=Path)
    rewards.add_argument("--assets", type=Path, required=True)
    rewards.add_argument("--out", type=Path, required=True)
    gen.add_argument(
        "--smoke",
        action="store_true",
        help="Two questions and two histories, written under OUT/smoke",
    )
    judge = sub.add_parser("grade")
    judge.add_argument("backend", choices=("glm", "deepseek"))
    judge.add_argument("bundles", type=Path, nargs="+")
    judge.add_argument(
        "--api-url",
        default=os.getenv("TUTOR_EVAL_API_URL", CFG["external_api_judge"]["base_url"]),
    )
    judge.add_argument(
        "--api-model",
        default=os.getenv("TUTOR_EVAL_API_MODEL", CFG["external_api_judge"]["model"]),
    )
    for command in (gen, judge):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--workers", type=int, default=8)
    paired = sub.add_parser("compare")
    paired.add_argument("folder", type=Path)
    table = sub.add_parser("report")
    table.add_argument("export", type=Path)
    table.add_argument(
        "--include-ablation", action=argparse.BooleanOptionalAction, default=True,
        help="Include offline B in the formal report (default: C, A and B)",
    )
    args = parser.parse_args()
    if args.action == "prepare-benchmarks":
        from .bench_assets import prepare as fetch

        print(json.dumps(fetch(args.assets.resolve()), indent=2))
        return
    if args.action == "score-mathtutorbench":
        from .bench_assets import prepared
        from .teacher_benches import score_math

        os.environ["CUDA_VISIBLE_DEVICES"] = device("teacher")
        score_math(args.bundle, args.out, prepared(args.assets))
        return
    if args.action == "report":
        print(json.dumps(report_abc(args.export, include_ablation=args.include_ablation), ensure_ascii=False, indent=2))
        return
    if args.action == "compare":
        print(json.dumps(compare(args.folder), indent=2))
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(os.getenv("SCREEN_ROOT", "/data/gaosunxiang/luobo_spark"))
    models = Path(os.getenv("MODEL_ROOT", root / "models"))
    py = os.getenv("EVAL_STUDENT_PYTHON", str(root / "mixed-screen/venv/bin/python"))
    work = args.out / "work"
    if args.action == "collect":
        test, sha = split(args.screen_dir)
        fixed = external(args.external)
        if args.checkpoint and args.arm == "base":
            parser.error("base always uses the registered official Spark weights")
        common = protocol(sha)
        if args.smoke:
            test, fixed = test[:2], fixed[:2]
            common["smoke"] = True
            args.out = args.out / "smoke"
            work = args.out / "work"
        if args.teacher_benchmarks:
            from .bench_assets import prepared
            from .bench_tasks import TASKS
            from .io import save

            new_assets = prepared(args.teacher_benchmarks)
            save(
                args.out / "export" / args.arm / "teacher-benchmarks.plan.json",
                {
                    "arm": args.arm,
                    "mathtutorbench": list(TASKS),
                    "mrbench": ["glm", "deepseek"],
                },
            )
        base = weights("spark", models)
        qwen = weights("student", models)
        teacher_gpus, gpu_s = collection_devices()
        execution = {
            "teacher_replicas": len(teacher_gpus),
            "routing": "stable-item-hash-v1",
            "workers": args.workers,
            "native_teacher": bool(os.getenv("SPARK_NATIVE_TEACHER_PYTHON")),
            "native_batch": os.environ.get("SPARK_NATIVE_BATCH", "4"),
            "native_code_sha": digest(ROOT / "src/vllm/native_spark.py"),
            "native_service_sha": digest(ROOT / "tutor_eval/spark_service.py"),
        }
        common["execution"] = execution
        path = (
            base
            if args.arm == "base"
            else (args.checkpoint or ROOT / "checkpoints" / args.arm / "model")
        )
        teacher_id = (
            model_spec("spark")["revision"]
            if args.arm == "base"
            else checkpoint_id(path)
        )
        spark_python = os.environ["TUTORRL_ROLLOUT_PYTHON"]

        def student():
            return serve(
                py,
                qwen,
                qwen,
                gpu_s,
                "qwen-student",
                work / "student.log",
                student=True,
            )

        with ExitStack() as stack:

            @remember
            def shared_teacher():
                # Called once on the owner thread. Each server serializes its native
                # GPU calls; separate processes do not share random generators.
                endpoints = []
                for i, gpu in enumerate(teacher_gpus):
                    engine = serve(
                        spark_python, path, base, gpu, args.arm,
                        work / f"{args.arm}-teacher-{i}.log",
                    )
                    endpoints.append(stack.enter_context(engine))
                return TeacherReplicas(endpoints)

            collect(
                args.out,
                args.arm,
                teacher_id,
                common,
                test,
                fixed,
                student,
                lambda: nullcontext(shared_teacher()),
                args.workers,
            )
            if args.teacher_benchmarks:
                from .teacher_benches import collect as collect_english

                collect_english(
                    args.out,
                    args.arm,
                    teacher_id,
                    new_assets,
                    shared_teacher,
                    args.workers,
                    args.smoke,
                    args.screen_dir / "train_10000.jsonl",
                    execution=execution,
                )
    else:
        if args.backend == "deepseek":
            if not args.api_url.startswith("https://"):
                parser.error("The remote judge URL must use HTTPS")
            token = os.getenv("TUTOR_EVAL_API_KEY")
            if not token and sys.stdin.isatty():
                token = getpass.getpass(f"API Key ({args.api_url}, hidden): ")
            if not token:
                parser.error(
                    "Enter the API key in a terminal or set TUTOR_EVAL_API_KEY"
                )
            model = args.api_model
            service = nullcontext(Endpoint(args.api_url, model, token))
        else:
            name = CFG["evaluation_judge"]
            revision = json.loads((ROOT / "config/spark/revisions.json").read_text())[
                name
            ]
            path = Path(
                os.getenv("EVAL_GLM_PATH", models / name.split("/")[-1])
            ).resolve()
            # The deployment normally symlinks to a pinned HF snapshot; also allow a
            # copied snapshot, recording its weight/config digest in all three reports.
            model = {"name": name, "checkpoint": checkpoint_id(path)}
            if path.parent.name == "snapshots":
                if path.name != revision:
                    raise ValueError(f"Unexpected GLM revision: {path}")
                model["revision"] = revision
            service = serve(
                os.getenv("EVAL_GLM_PYTHON", py),
                path,
                path,
                device("glm"),
                name,
                work / "glm.log",
            )
        with service as actor:
            for bundle in args.bundles:
                grade(bundle, args.out, args.backend, actor, model, args.workers)


if __name__ == "__main__":
    main()
