import argparse
import hashlib
import json
from pathlib import Path

from .actors import ChatServer
from .classroom import propose, screen
from .data import assign, prepare_bigmath, prepare_cmm, prepare_external
from .evaluation import CONDITIONS, check_training_protocol, evaluate, summarize
from .io import digest, rows, validate, write_rows

ROLES = {
    "student": ("http://localhost:8102/v1", "Qwen/Qwen3-4B-Instruct-2507"),
    "judge": ("http://localhost:8103/v1", "Qwen/Qwen2.5-7B-Instruct"),
}


def parser():
    p = argparse.ArgumentParser(description="Spark 多轮数学辅导 GRPO")
    cmds = p.add_subparsers(dest="command", required=True)

    def command(name, info):
        return cmds.add_parser(name, help=info)

    def files(cmd):
        cmd.add_argument("--input", required=True)
        cmd.add_argument("--out", required=True)

    def actors(cmd, roles=("student", "judge")):
        for role in roles:
            url, model = ROLES[role]
            cmd.add_argument(
                "--" + role + "-url",
                default=url,
                help="已部署服务的 /v1 地址，默认 %(default)s",
            )
            cmd.add_argument(
                "--" + role + "-model",
                default=model,
                help="服务注册的固定版本名，默认 %(default)s",
            )
        cmd.add_argument("--seed", type=int, default=42)

    def spark(cmd):
        cmd.add_argument(
            "--teacher", required=True, help="服务器上已下载的 Spark 模型目录"
        )
        cmd.add_argument("--device", default="cuda:0")

    sol = command("solve", "评估老师独立解题，输出逐题答案和关键推导判定")
    files(sol)
    spark(sol)
    actors(sol, ("judge",))
    sol.add_argument("--adapter")
    sol.add_argument("--thinking", choices=["off", "high"], default="off")
    sol.add_argument("--tokens", type=int, default=1024)
    prep = command("prepare", "按已登记的 CMM 或 Big-Math ID 筛选服务器原始文件")
    files(prep)
    prep.add_argument(
        "--source",
        choices=["cmm", "bigmath", "gaokao", "cjeval", "cmath"],
        required=True,
    )
    prep.add_argument("--index", help="筛题候选清单.json")
    allocate = command("assign", "检查跨用途的人工题族分配并导出指定划分")
    files(allocate)
    allocate.add_argument("--manifest", required=True)
    allocate.add_argument("--split", required=True)
    scr = command("screen", "用官方 Spark 和冻结学生按 8/16 次采样筛选训练难度")
    files(scr)
    scr.add_argument(
        "--student-trials",
        type=int,
        choices=[64],
        help="正式万题筛选固定 64 次，小批默认 8/16",
    )
    actors(scr)
    spark(scr)
    dr = command("drafts", "现场生成草稿并记录最多六次筛选结果")
    files(dr)
    actors(dr)
    freeze = command("freeze", "从已审核的草稿候选冻结训练或测试状态")
    files(freeze)
    cal = command("calibrate", "固定草稿上比较同一学生收到专家提示和中性提示后的续步")
    files(cal)
    actors(cal)
    tr = command("train", "直接从官方 Spark 开始或恢复 A/B GRPO")
    files(tr)
    actors(tr)
    spark(tr)
    tr.add_argument("--arm", choices=["A", "B"], required=True)
    tr.add_argument("--max-updates", type=int)
    tr.add_argument(
        "--paper-scale",
        action="store_true",
        help="验证 2,000 个双状态题族，分成 300 次更新",
    )
    tr.add_argument("--resume", action="store_true")
    ev = command("evaluate", "对一个条件运行相同的冻结测试协议")
    files(ev)
    actors(ev)
    spark(ev)
    ev.add_argument("--condition", choices=CONDITIONS, required=True)
    ev.add_argument("--adapter", help="由 train 生成的 step-XXXXX/adapter 路径")
    report = command("report", "检查四组配对数据并做题族 bootstrap")
    report.add_argument("files", nargs=4)
    report.add_argument("--seed", type=int, default=42)
    report.add_argument("--states", help="核对 evaluate 使用的冻结草稿及回放种子")
    report.add_argument(
        "--questions", help="冻结的原始问题清单，用于报告无草稿的题和覆盖率"
    )
    report.add_argument("--eval-seed", type=int, default=42, help="evaluate 的种子")
    review = command(
        "blind-review", "从四组配对终测中抽取 Z/A/B 匿名对话，供数学教师复核"
    )
    review.add_argument("files", nargs=4, help="与 report 相同的四份评测输出")
    review.add_argument("--states", required=True, help="评测时的冻结 test.states")
    review.add_argument("--out", required=True)
    review.add_argument("--families", type=int, default=15)
    review.add_argument("--replica", type=int, choices=(0, 1), default=0)
    review.add_argument("--seed", type=int, default=42, help="盲审抽样和打乱顺序的种子")
    review.add_argument("--eval-seed", type=int, default=42, help="evaluate 使用的种子")
    return p


def fixed_states(records):
    seen = set()
    selected = []
    for row in records:
        if type(row.get("selected")) is not bool:
            raise ValueError("Each draft must have a boolean selected flag")
        if not row["selected"]:
            continue
        key = (row["family"], row["kind"])
        if key in seen:
            raise ValueError(f"Multiple selected drafts: {key}")
        seen.add(key)
        selected.append({**row, "state_id": f"{row['id']}:{row['kind']}"})
    validate(selected, {selected[0]["split"]} if selected else set(), states=True)
    return selected


def protocol_for(args):
    path = Path(args.teacher).resolve(strict=True)
    files = (
        "config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    suite = Path(__file__).parent
    return {
        "teacher_base": str(path),
        "base_config": {
            f: hashlib.sha256((path / f).read_bytes()).hexdigest()
            for f in files
            if (path / f).is_file()
        },
        "student": args.student_model,
        "judge": args.judge_model,
        "code": digest({f.name: f.read_text() for f in sorted(suite.glob("*.py"))}),
    }


def check_record_roles(records, student, judge):
    for record in records:
        for field, model in (
            ("student_model", student.model),
            ("judge_model", judge.model),
        ):
            if record.get(field) != model:
                raise ValueError(
                    f"{record['id']}: expected {field}={model!r}; recorded {record.get(field)!r}"
                )


def main():
    args = parser().parse_args()
    cmd = args.command
    if cmd == "report":
        print(
            json.dumps(
                summarize(
                    args.files,
                    args.seed,
                    states_path=args.states,
                    questions_path=args.questions,
                    eval_seed=args.eval_seed,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if cmd == "blind-review":
        from .review import export_review

        result = export_review(
            args.files,
            args.states,
            args.out,
            families=args.families,
            replica=args.replica,
            seed=args.seed,
            eval_seed=args.eval_seed,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if cmd == "prepare":
        if args.source not in {"cmm", "bigmath"}:
            write_rows(args.out, prepare_external(args.input, args.source))
            return
        if not args.index:
            raise ValueError("--index required for registered training sources")
        make = prepare_cmm if args.source == "cmm" else prepare_bigmath
        write_rows(args.out, make(args.input, args.index))
        return
    if cmd == "assign":
        write_rows(args.out, assign(args.input, args.manifest, args.split))
        return
    records = list(rows(args.input))
    if cmd == "solve":
        from .policy import Policy
        from .calibration import solve

        validate(records, {"smoke", "placement", "dev", "test"})
        policy = Policy(args.teacher, args.device, adapter=args.adapter)
        policy.thinking = args.thinking == "high"
        write_rows(
            args.out,
            solve(
                records,
                policy,
                ChatServer(args.judge_url, args.judge_model),
                args.seed,
                args.tokens,
                args.thinking,
            ),
        )
        return
    if cmd == "freeze":
        frozen = fixed_states(records)
        if frozen[0]["split"] == "smoke":
            first = {}
            for state in frozen:
                first.setdefault(state["family"], state)
            frozen = list(first.values())
            if len(frozen) != len({r["family"] for r in records}):
                raise ValueError("No usable draft for one or more smoke questions")
        write_rows(args.out, frozen)
        return
    student = ChatServer(args.student_url, args.student_model)
    judge = ChatServer(args.judge_url, args.judge_model)
    if cmd == "drafts":
        validate(
            records,
            {"smoke", "student_calibration", "train", "test", "dev", "placement"},
        )
        if len({r["split"] for r in records}) != 1:
            raise ValueError("Generate one split at a time")
        if records[0]["split"] == "train":
            if any(type(q.get("qualified")) is not bool for q in records):
                raise ValueError("Run screen before generating formal training drafts")
            check_record_roles(records, student, judge)
        candidates = (
            r
            for q in records
            if q.get("qualified", True)
            for r in propose(q, student, judge, args.seed)
        )
        write_rows(args.out, candidates)
        return
    if cmd == "calibrate":
        from .calibration import responses

        validate(records, {"student_calibration"}, states=True)
        check_record_roles(records, student, judge)
        write_rows(args.out, responses(records, student, judge, args.seed))
        return
    if cmd == "screen":
        from .policy import Policy

        validate(records, {"train"})
        teacher = Policy(args.teacher, args.device)
        screening_protocol = protocol_for(args)
        write_rows(
            args.out,
            (
                {
                    **screen(
                        q,
                        teacher,
                        student,
                        judge,
                        args.seed,
                        trials=args.student_trials,
                    ),
                    "screen_protocol": screening_protocol,
                    "screen_seed": args.seed,
                }
                for q in records
            ),
        )
        return
    purpose = (
        {"train", "smoke"} if cmd == "train" else {"test", "dev", "placement", "smoke"}
    )
    validate(records, purpose, states=True)
    if len({r["split"] for r in records}) != 1:
        raise ValueError("One split per run")
    check_record_roles(records, student, judge)
    protocol = protocol_for(args)
    if cmd == "train":
        from .train import run

        if records[0]["split"] == "train":
            counts = {}
            for r in records:
                counts.setdefault(r["family"], []).append(r["kind"])
            if any(sorted(v) != ["progress", "stuck"] for v in counts.values()):
                raise ValueError(
                    "Training requires one frozen draft of each kind per family"
                )
        run(args, records, student, judge, protocol)
        return
    teacher = None
    if (args.condition in {"A", "B"}) != bool(args.adapter):
        raise ValueError("Only A/B require their trained adapter")
    provenance = None
    if args.adapter:
        saved = json.loads(
            (Path(args.adapter).resolve().parent / "run.json").read_text()
        )
        meta = saved["identity"]
        provenance = {
            "step": saved["step"],
            **{k: v for k, v in meta.items() if k != "arm"},
        }
        if meta["arm"] != args.condition:
            raise ValueError("Adapter was trained for a different arm")
        check_training_protocol(meta["protocol"], protocol)
    if args.condition != "none":
        from .policy import Policy

        teacher = Policy(args.teacher, args.device, adapter=args.adapter)
    write_rows(
        args.out,
        evaluate(
            records,
            teacher,
            student,
            judge,
            args.seed,
            args.condition,
            protocol,
            provenance,
        ),
    )


if __name__ == "__main__":
    main()
