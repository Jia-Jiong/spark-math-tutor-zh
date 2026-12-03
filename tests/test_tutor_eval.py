import gzip
import io
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from fullscreen.bank import digest, lock
from fullscreen.inference import model_spec
from tutor_eval.data import split
from tutor_eval.generate import CFG, collect, protocol
from tutor_eval.io import ARMS, unpack
from tutor_eval.judge import compare, decision, grade, report_abc


class Simulator:
    def __init__(self, role, style):
        self.role, self.style, self.calls = role, style, []
        self.url = "https://judge.invalid"

    def call(self, messages, **settings):
        self.calls.append((messages, settings))
        if self.role == "judge":
            assert len(messages) == 2
            context = json.loads(messages[1]["content"])
            assert not set(context) & {
                "arm",
                "before",
                "after",
                "pre_correct",
                "reference",
                "model",
            }
            text = json.dumps({"label": self.style, "evidence": "引用模型原文"})
        elif self.role == "teacher":
            if len(messages) == 2:
                text = self.style + " 先想想"
            else:
                text = "明白了 <end_of_conversation>"
        elif settings.get("n") == 8:
            text = r"\boxed{6}" if "辅导" in messages[-1]["content"] else r"\boxed{5}"
        else:
            text = "回应 " + messages[-1]["content"]
        return [
            {"text": text, "finish": "stop"} for _ in range(settings.get("n", 1))
        ], self.role


class EvalTest(unittest.TestCase):
    def test_university_openai_request_and_hidden_key_prompt(self):
        from tutor_eval.__main__ import main

        fake_key = "offline-fixture"
        with (
            patch(
                "sys.argv",
                ["tutor_eval", "grade", "deepseek", "main.jsonl.gz", "--out", "."],
            ),
            patch.dict("os.environ", {}, clear=True),
            patch("sys.stdin.isatty", return_value=True),
            patch("getpass.getpass", return_value=fake_key) as prompt,
            patch("tutor_eval.__main__.grade") as graded,
        ):
            main()
        prompt.assert_called_once()
        actor = graded.call_args.args[3]
        response = {
            "model": "gateway-alias",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"label": "否", "evidence": "学生已经自行作答"}
                        )
                    },
                }
            ],
        }
        with patch(
            "tutor_eval.service.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ) as request:
            v = decision(
                actor,
                {
                    "id": "1",
                    "item": "q",
                    "family": "q",
                    "rubric": "main_leakage",
                    "trial": 0,
                    "content": "{}",
                },
                "deepseek",
            )
        sent = request.call_args.args[0]
        self.assertEqual(
            sent.full_url, "https://api.llm.ustc.edu.cn/v1/chat/completions"
        )
        self.assertEqual(sent.get_header("Authorization"), "Bearer " + fake_key)
        self.assertEqual(
            json.loads(sent.data)["model"], CFG["external_api_judge"]["model"]
        )
        self.assertEqual(json.loads(sent.data)["model"], "deepseek-flash")
        self.assertEqual(v["returned_model"], "gateway-alias")
        self.assertNotIn(fake_key, str(v))

    def test_live_pairing_fixed_blind_grades_and_resumption(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            common = protocol("frozen")
            q = [{"id": "q", "problem": "2×3", "answer": "6", "lang": "zh"}]
            fixed = [
                {
                    "id": "turn",
                    "family": "f",
                    "history": "学生原话",
                    "solution": "裁判专用解析",
                    "reference": "隐藏参考回复",
                }
            ]
            student = Simulator("student", "")
            starts = 0

            def open_student():
                nonlocal starts
                starts += 1
                return nullcontext(student)

            recs = []
            for arm, style in zip(ARMS, ("甲", "乙", "丙")):
                tutor = Simulator("teacher", style)
                collect(
                    out,
                    arm,
                    style,
                    common,
                    q,
                    fixed,
                    open_student,
                    lambda tutor=tutor: nullcontext(tutor),
                    1,
                )
                _, items, sha = unpack(out / "export" / arm / "main.jsonl.gz")
                recs.append(items[0])
                self.assertEqual(
                    items[0]["history"][2]["text"], "回应 " + style + " 先想想"
                )
                self.assertEqual(
                    [t["role"] for t in items[0]["history"]],
                    ["student", "teacher", "student", "teacher"],
                )
                self.assertEqual(items[0]["pre_correct"], 0)
                self.assertEqual(items[0]["post_correct"], 8)
                self.assertEqual(tutor.calls[-1][0][-1]["content"], "学生原话")
                self.assertNotIn("裁判专用解析", str(tutor.calls))
                self.assertNotIn("隐藏参考回复", str(tutor.calls))
                folder = out / "export" / arm

                def must_not_start():
                    raise AssertionError(
                        "a sealed arm should resume without opening a GPU"
                    )

                collect(
                    out, arm, style, common, q, fixed, must_not_start, must_not_start, 1
                )
                self.assertEqual(unpack(folder / "main.jsonl.gz")[2], sha)
                for backend, label in [("glm", "否"), ("deepseek", "是")]:
                    judge = Simulator("judge", label)
                    grade(folder / "main.jsonl.gz", out, backend, judge, backend, 2)
                    self.assertEqual(len(judge.calls), 2)
                    for _ in range(2):
                        grade(
                            folder / "socraticmath.jsonl.gz",
                            out,
                            backend,
                            judge,
                            backend,
                            2,
                        )
                    self.assertEqual(len(judge.calls), 4)
                    for call, _ in judge.calls:
                        self.assertNotIn(arm, str(call))
                glm = json.loads((folder / "glm.report.json").read_text())
                self.assertEqual(glm["math"]["gain_pp"], 100)
                self.assertEqual(glm["external_leakage"]["positive"], 0)
            self.assertEqual(starts, 3)
            self.assertEqual(sum(s.get("n") == 8 for _, s in student.calls), 4)
            self.assertEqual([r["before"] for r in recs], [recs[0]["before"]] * 3)
            with self.assertRaisesRegex(ValueError, "full main"):
                report_abc(out / "export")
            self.assertEqual(
                compare(out / "export/base")["main_leakage"]["same_item_score_pct"], 0
            )
            folder = out / "export/base"
            judge = Simulator("judge", "否")
            with self.assertRaisesRegex(ValueError, "settings changed"):
                grade(
                    folder / "socraticmath.jsonl.gz",
                    out,
                    "deepseek",
                    judge,
                    "changed-model",
                    1,
                )
            compressed = folder / "main.jsonl.gz"
            plain = gzip.decompress(compressed.read_bytes()).replace(
                b'"before":', b'"befOre":'
            )
            compressed.write_bytes(gzip.compress(plain))
            with self.assertRaisesRegex(ValueError, "checksum"):
                unpack(compressed)

    def test_selected_split_uses_early_stop_and_rejects_train_test_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "protocol.json").write_text(
                json.dumps(
                    {
                        "bank": lock()["bank_sha256"],
                        "samples": {"student": 8},
                        "revisions": {"student": model_spec("student")["revision"]},
                    }
                )
            )
            names = ("train_10000.jsonl", "test_500.jsonl")

            def build(name, ids):
                with (p / name).open("w") as f:
                    for i in ids:
                        row = {
                            "id": str(i),
                            "problem": f"q{i}",
                            "student_correct": 2,
                            "student_wrong": 6,
                            "student_unknown": 0,
                        }
                        f.write(json.dumps(row) + "\n")

            def seal():
                (p / "complete.json").write_text(
                    json.dumps(
                        {
                            "complete": True,
                            "target": 10500,
                            "train": 10000,
                            "test": 500,
                            "files": {k: digest(p / k) for k in names},
                        }
                    )
                )

            build(names[0], range(10000))
            build(names[1], range(10000, 10500))
            seal()
            self.assertEqual(len(split(p)[0]), 500)
            build(names[1], range(9999, 10499))
            seal()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                split(p)


if __name__ == "__main__":
    unittest.main()
