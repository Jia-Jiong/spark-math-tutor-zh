import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from spark_tutor.__main__ import check_record_roles, fixed_states, parser
from spark_tutor.classroom import advantage, rollout
from spark_tutor.data import assign, scalar
from spark_tutor.evaluation import (
    CONDITIONS,
    check_training_protocol,
    evaluate,
    summarize,
)
from spark_tutor.io import rows, write_rows
from spark_tutor.review import export_review


def state(kind="stuck"):
    return {
        "id": "unit",
        "family": "family",
        "split": "test",
        "question": "公开题面",
        "draft": "公开草稿",
        "answer": "2",
        "solution": "PRIVATE-SOLUTION",
        "step": "PRIVATE-STEP",
        "alternatives": "PRIVATE-ALTERNATIVE",
        "kind": kind,
        "state_id": "unit:" + kind,
    }


class Teacher:
    def reply(self, messages, seed, limit, temperature, trace):
        assert "PRIVATE-" not in str(messages)
        return SimpleNamespace(text="请说明理由。")


class Student:
    def chat(self, system, user, seed, limit, temperature):
        assert "PRIVATE-" not in user
        if "最终答案：" in user:
            return "终局独有内容\n最终答案：2"
        if "你现在能推进" in user:
            assert "终局独有内容" not in user
            return "这是独立续步。"
        return "我的推导。"


class Judge:
    def __init__(self, gave_step):
        self.gave_step = gave_step

    def chat(self, system, user, seed, limit, temperature):
        assert "终局独有内容" not in user
        assert "PRIVATE-STEP" in user
        return json.dumps(
            {
                "leak": 0,
                "wrong": 0,
                "vague": 0,
                "gave_step": self.gave_step,
                "step_correct": 1,
                "reason": "test",
            }
        )


PROTOCOL = {
    "teacher_base": "/spark",
    "base_config": {"config.json": "base"},
    "student": "student",
    "judge": "judge",
    "code": "version",
}


def evaluated_runs(directory, states):
    paths = []
    for condition in CONDITIONS:
        path = Path(directory) / condition
        records = evaluate(
            states,
            None if condition == "none" else Teacher(),
            Student(),
            Judge(int(condition == "A")),
            42,
            condition,
            PROTOCOL,
            {"step": 6, "protocol": PROTOCOL} if condition in {"A", "B"} else None,
        )
        write_rows(path, records)
        paths.append(path)
    return paths


class ProtocolTests(unittest.TestCase):
    def test_private_rubric_and_reward_ablation(self):
        free, _ = rollout(state(), Teacher(), Student(), Judge(0), 5)
        copied, _ = rollout(state(), Teacher(), Student(), Judge(1), 5)
        self.assertTrue(free["numeric_check"])
        self.assertEqual(free["scores"]["F"], 1)
        self.assertEqual(free["scores"]["A"], copied["scores"]["A"])
        self.assertEqual(free["scores"]["B"] - copied["scores"]["B"], 0.25)
        self.assertEqual(advantage([1] * 4), [0] * 4)

    def test_symbolic_final_is_judged_without_access_to_step_branch(self):
        class SymbolicStudent(Student):
            def chat(self, system, user, seed, limit, temperature):
                if "最终答案：" in user:
                    return "终局独有内容\n最终答案：a+b"
                return super().chat(system, user, seed, limit, temperature)

        class SplitJudge(Judge):
            def chat(self, system, user, seed, limit, temperature):
                if "学生终局作答" in user:
                    assert "终局独有内容" in user
                    assert "PRIVATE-STEP" not in user and "这是独立续步" not in user
                    return json.dumps({"final_correct": 1, "reason": "等价式"})
                return super().chat(system, user, seed, limit, temperature)

        row, _ = rollout(
            dict(state(), answer="b+a"), Teacher(), SymbolicStudent(), SplitJudge(1), 7
        )
        self.assertFalse(row["numeric_check"])
        self.assertEqual((row["scores"]["F"], row["scores"]["U"]), (1, 0))
        self.assertEqual(row["scoring"]["final_reason"], "等价式")

    def test_single_student_and_shared_judge(self):
        actors = parser().parse_args(
            [
                "evaluate",
                "--input",
                "s",
                "--out",
                "z",
                "--teacher",
                "base",
                "--condition",
                "Z",
            ]
        )
        self.assertEqual(actors.student_model, "Qwen/Qwen3-4B-Instruct-2507")
        self.assertEqual(actors.judge_model, "Qwen/Qwen2.5-7B-Instruct")
        student, judge = SimpleNamespace(model="s"), SimpleNamespace(model="j")
        row = dict(state(), student_model="s", judge_model="j")
        check_record_roles([row], student, judge)
        for key in ("student_model", "judge_model"):
            with self.assertRaisesRegex(ValueError, key):
                check_record_roles([dict(row, **{key: "different"})], student, judge)
        for key in ("teacher_base", "base_config", "student", "judge"):
            with self.assertRaisesRegex(ValueError, key):
                check_training_protocol(dict(PROTOCOL, **{key: "other"}), PROTOCOL)

    def test_fraction_equivalence_and_no_expression_execution(self):
        self.assertEqual(scalar(r"$\frac{2}{4}$"), scalar("0.5"))
        self.assertIsNone(scalar("2;3"))
        self.assertIsNone(scalar("1/0"))

    def test_no_partial_publication(self):
        def failure():
            yield {"a": 1}
            raise ValueError("stop")

        with TemporaryDirectory() as d:
            path = Path(d) / "example.jsonl"
            with self.assertRaises(ValueError):
                write_rows(path, failure())
            self.assertFalse(path.exists())
            write_rows(path, [{"a": 1}])
            with self.assertRaises(FileExistsError):
                write_rows(path, [{"a": 2}])

    def test_assignment_rejects_leakage_and_duplicate_drafts(self):
        with TemporaryDirectory() as d:
            pool, manifest = Path(d) / "pool", Path(d) / "roles"
            write_rows(pool, [state(), dict(state(), id="other", question="another")])
            write_rows(
                manifest,
                [
                    {"id": "unit", "family": "same", "split": "train"},
                    {"id": "other", "family": "same", "split": "test"},
                ],
            )
            with self.assertRaises(ValueError):
                assign(pool, manifest, "train")
        row = dict(state(), selected=True)
        with self.assertRaises(ValueError):
            fixed_states([row, row])

    def test_paired_protocol_and_family_bootstrap(self):
        states = [state("stuck"), state("progress")]
        with TemporaryDirectory() as d:
            paths = evaluated_runs(d, states)
            report = summarize(paths, 42, bootstrap=100)
            self.assertEqual(report["paired_families"], 1)
            self.assertEqual(report["paired_differences"]["B-A"]["U"], 1)
            text = paths[-1].read_text()
            paths[-1].write_text(text.replace('"step": 6', '"step": 7'))
            with self.assertRaises(ValueError):
                summarize(paths, 42)
            paths[-1].write_text(text.split("\n", 1)[1])
            with self.assertRaises(ValueError):
                summarize(paths, 42)

    def test_report_rejects_common_training_judge_that_differs_from_evaluation(self):
        with TemporaryDirectory() as d:
            paths = evaluated_runs(d, [state(), state("progress")])
            for path in paths[-2:]:
                recs = list(rows(path))
                for r in recs:
                    r["training"]["protocol"]["judge"] = "other judge"
                path.write_text("".join(json.dumps(r) + "\n" for r in recs))
            with self.assertRaisesRegex(ValueError, "judge"):
                summarize(paths, 42)

    def test_registered_questions_include_draft_attrition(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            states = [state(), state("progress")]
            paths = evaluated_runs(d, states)
            write_rows(root / "states", states)
            write_rows(
                root / "questions",
                [
                    dict(states[0], source="exam"),
                    dict(states[0], id="missing", family="missing", source="bank"),
                ],
            )

            def report(**kwargs):
                return summarize(
                    paths,
                    42,
                    bootstrap=10,
                    states_path=root / "states",
                    questions_path=root / "questions",
                    **kwargs,
                )

            result = report()
            self.assertEqual(result["paired_family_coverage"], 0.5)
            self.assertEqual(result["questions_without_drafts"], ["missing"])
            self.assertEqual(
                result["by_source"]["exam"]["rates"]["B"]["F"],
                result["rates"]["B"]["F"],
            )
            self.assertEqual(result["by_source"]["bank"]["paired_family_coverage"], 0)
            self.assertIsNone(result["by_source"]["bank"]["rates"]["B"]["U"])
            with self.assertRaisesRegex(ValueError, "evaluation seed"):
                report(eval_seed=10)
            for path in paths:
                records = list(rows(path))
                records[0]["id"] = "different-question"
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
            with self.assertRaisesRegex(ValueError, "registered question"):
                report()

    def test_static_import_of_indented_numeric_options_and_family_variants(self):
        import hashlib
        from prepare_local_math import families
        from spark_tutor.data import prepare_cmm

        with TemporaryDirectory() as d:
            path, index = Path(d) / "raw", Path(d) / "index"
            write_rows(
                path,
                [
                    {
                        "id": "1",
                        "level": "高一",
                        "question": "示例题目",
                        "answer": "C",
                        "options": "A. 5\n    B. 7\n    C. 9",
                        "analysis": "示例解析",
                    }
                ],
            )
            index.write_text(
                json.dumps(
                    {
                        "cmm_numeric_candidates": {
                            "input_sha256": hashlib.sha256(
                                path.read_bytes()
                            ).hexdigest(),
                            "by_stage": {},
                        },
                        "cmm_supplemental_candidates": {
                            "by_source_type": {
                                "numeric_options": {"高中": {"source_ids": ["1"]}}
                            }
                        },
                    }
                )
            )
            self.assertEqual(next(prepare_cmm(path, index))["answer"], "9")
        groups, edges = families(
            [
                {"id": "train", "question": "已知线段长 3 厘米，求它的两倍。\nA. 6"},
                {"id": "test", "question": "题目内容: 已知线段长 7 厘米，求它的两倍。"},
            ]
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(edges), 1)

    def test_blind_export_pairs_topics_and_keeps_key_private(self):
        states = [
            dict(
                state(k),
                id=f"q{i}",
                family=f"f{i}",
                state_id=f"q{i}:{k}",
                topic=("函数" if i < 2 else "数列"),
            )
            for i in range(4)
            for k in ("progress", "stuck")
            if i != 3 or k == "stuck"
        ]
        with TemporaryDirectory() as d:
            root = Path(d)
            paths = evaluated_runs(d, states)
            frozen = root / "states"
            write_rows(frozen, states)

            def export(out, **extra):
                return export_review(
                    paths,
                    frozen,
                    root / out,
                    families=2,
                    seed=6,
                    replica=0,
                    eval_seed=extra.get("eval_seed", 42),
                )

            result = export("first")
            self.assertEqual(result["sampled_by_topic"], {"函数": 1, "数列": 1})
            self.assertEqual(result["dialogs"], 12)
            key = list(rows(root / "first/private/key.jsonl"))
            public = list(rows(root / "first/reviewers/dialogs.jsonl"))
            self.assertEqual(len({r["盲审编号"] for r in public}), 12)
            for item, k in zip(public, key):
                self.assertEqual(item["盲审编号"], k["review_id"])
                self.assertEqual(k["replica"], 0)
                self.assertNotEqual(k["family"], "f3")
                self.assertTrue(
                    {
                        "condition",
                        "automatic",
                        "scores",
                        "protocol",
                        "family",
                    }.isdisjoint(item)
                )
                self.assertNotIn("终局独有内容", str(item))
            for f in {r["family"] for r in key}:
                self.assertEqual(
                    {(r["condition"], r["kind"]) for r in key if r["family"] == f},
                    {(a, k) for a in ("Z", "A", "B") for k in ("stuck", "progress")},
                )
            export("repeat")
            self.assertEqual(key, list(rows(root / "repeat/private/key.jsonl")))
            with self.assertRaises(FileExistsError):
                export("first")
            with self.assertRaisesRegex(ValueError, "seed"):
                export("wrong", eval_seed=8)
            updated = [dict(r, step="changed") for r in states]
            frozen = root / "altered"
            write_rows(frozen, updated)
            with self.assertRaisesRegex(ValueError, "Frozen"):
                export("altered-out")
            self.assertFalse((root / "altered-out").exists())

    def test_smoke_manifest_row_hash_and_external_holdout(self):
        import hashlib
        from spark_tutor.data import prepare_bigmath, prepare_external

        with TemporaryDirectory() as d:
            d = Path(d)
            write_rows(d / "math", [{"problem": "made up for the test", "answer": "2"}])
            spec = {
                "train_row_idx_0based": 0,
                "private_step_candidate_zh": "中间步",
                "problem_sha256": hashlib.sha256(b"made up for the test").hexdigest(),
            }
            index = d / "index"
            index.write_text(json.dumps({"big_math_smoke": {"items": [spec]}}))
            self.assertEqual(
                list(prepare_bigmath(d / "math", index))[0]["split"], "smoke"
            )
            spec["problem_sha256"] = "invalid"
            index.write_text(json.dumps({"big_math_smoke": {"items": [spec]}}))
            with self.assertRaises(ValueError):
                list(prepare_bigmath(d / "math", index))
            write_rows(
                d / "raw", [{"grade": 4, "question": "synthetic", "golden": "2"}]
            )
            imported = list(prepare_external(d / "raw", "cmath"))
            write_rows(d / "pool", imported)
            write_rows(
                d / "allocation",
                [{"id": imported[0]["id"], "family": "f", "split": "train"}],
            )
            with self.assertRaises(ValueError):
                assign(d / "pool", d / "allocation", "train")
