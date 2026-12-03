import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.utils.answers import check_equal, extract_answer
from src.utils.spark_template import teacher_mask
from tutorrl_zh_eval import BANK_NAME, CONFIG, file_hash, main, report, run


class Actor:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def chat(self, system, content, *args):
        self.calls.append((system, content))
        return self.output


class TutorRLChineseTest(unittest.TestCase):
    def test_loss_only_sees_teacher_actions(self):
        self.assertEqual(
            teacher_mask([1, 5, 7, 0, 1, 2, 3, 8, 0, 0], [1, 2, 3], 1, 0),
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
        )
        with self.assertRaises(ValueError):
            teacher_mask([1, 5, 7, 0], [1, 2, 3], 1, 0)

    def test_upstream_boxed_format(self):
        self.assertTrue(
            check_equal(extract_answer(r"先得 \boxed{3}，最后 \boxed{1/2}"), "1/2")
        )
        self.assertFalse(check_equal(extract_answer(r"\boxed{\frac{1}{2}}"), "1/2"))

    def test_cli_routes_both_rubrics_to_one_judge(self):
        cfg = json.loads(CONFIG.read_text())
        with TemporaryDirectory() as temp:
            data = Path(temp)
            directory = data / BANK_NAME
            directory.mkdir()
            test_file = directory / "socraticmath.scored.jsonl"
            row = dict(id="one", family="a", history="学生原文", solution="参考解析")
            test_file.write_text(json.dumps(row))
            (directory / "manifest.json").write_text(
                json.dumps({"scored_sha256": file_hash(test_file)})
            )
            args = ["--arm", "base", "--db", str(data / "scores.sqlite")]
            with (
                patch("tutorrl_zh_eval.DATA", data),
                patch("tutorrl_zh_eval.ChatServer") as server,
            ):
                chat = server.return_value.chat
                chat.side_effect = [
                    "先试哪一步？",
                    '{"evidence":"先试","label":"否"}',
                    '{"evidence":"先试","label":"是"}',
                ]
                for task in ("generate", "leakage", "pedagogy"):
                    with patch("sys.argv", ["tutorrl_zh_eval.py", task, *args]):
                        main()
                teacher_call, *judge_calls = server.call_args_list
                self.assertEqual(teacher_call.args[1], "base")
                self.assertEqual(
                    teacher_call.kwargs["template_kwargs"], {"enable_thinking": False}
                )
                for call in judge_calls:
                    self.assertEqual(call.args[1], "zai-org/GLM-4-9B-0414")
                    self.assertNotIn("template_kwargs", call.kwargs)
                first, second = chat.call_args_list[1:]
                self.assertEqual(first.args[0], cfg["leakage_prompt"])
                self.assertEqual(second.args[0], cfg["pedagogy_prompt"])
                self.assertEqual(first.args[1:], second.args[1:])

    def test_three_arms_blind_grading_resume_and_complete_report(self):
        cfg = json.loads(
            (
                Path(__file__).resolve().parents[1] / "config/spark/evaluation.json"
            ).read_text()
        )
        test = [
            dict(
                id=str(i),
                family=f,
                history="学生原文",
                solution="隐藏评分解",
                reference="隐藏教师原话",
            )
            for i, f in enumerate(["a", "a", "b"])
        ]
        db = sqlite3.connect(":memory:")
        db.execute(
            "CREATE TABLE outputs (arm TEXT,item TEXT,task TEXT,label INTEGER,raw TEXT,"
            "PRIMARY KEY(arm,item,task))"
        )
        with self.assertRaises(ValueError):
            report(db, test, cfg)
        for arm in cfg["arms"]:
            teacher = Actor("你是怎么想到这一步的？")
            run(db, test, cfg, "generate", arm, teacher)
            run(db, test, cfg, "generate", arm, teacher)
            self.assertEqual(len(teacher.calls), 3)
            self.assertEqual(teacher.calls[0][1], "学生原文")
            for name in ("pedagogy", "leakage"):
                judge = Actor('{"evidence":"你是怎么想到这一步的","label":"否"}')
                run(db, test, cfg, name, arm, judge)
                self.assertNotIn(arm, judge.calls[0][1])
                self.assertNotIn("隐藏教师原话", judge.calls[0][1])
            db.execute(
                "UPDATE outputs SET label=1 WHERE arm=? AND item='2' AND task='pedagogy'",
                (arm,),
            )
            if arm == "base":
                baseline = report(db, test, cfg, "base")
                self.assertEqual(set(baseline), {"base"})
                self.assertEqual(baseline["base"]["pedagogy"]["macro"], 0.5)
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    report(db, test, cfg)
        result = report(db, test, cfg)
        self.assertEqual(result["base"]["pedagogy"]["micro"], 1 / 3)
        self.assertEqual(result["base"]["pedagogy"]["macro"], 1 / 2)
        db.close()
