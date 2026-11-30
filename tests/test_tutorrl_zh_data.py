import json
import sqlite3
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from spark_tutor.io import write_rows
from tutorrl_zh_bank import (
    HeldOut,
    arithmetic,
    source_steps,
    stem,
    tal_numbers,
    text_issue,
)
from tutorrl_zh_data import file_hash, register_splits, screen, usable_contexts
from tutorrl_zh_screen import pending_batches, project_remaining, visible_devices


class ChineseTutorBankTest(unittest.TestCase):
    def test_four_devices_preserve_allocation_and_queue_order(self):
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES="4,5,6,7"):
            self.assertEqual(visible_devices(4), ["4", "5", "6", "7"])
            with self.assertRaises(ValueError):
                visible_devices(5)
        scope = [dict(id=str(i), problem="题目") for i in range(8)]
        scores = {"7": 1}
        batches = pending_batches(scope, scores, 1, 2)
        self.assertEqual(next(batches)[0][0], "0")
        self.assertEqual(next(batches)[0][0], "1")
        scores["1"] = 1
        self.assertEqual(next(batches)[0][0], "2")
        scores["0"] = 1
        self.assertEqual(list(batches), [])

    def test_eta_respects_queue_and_reports_exhaustion(self):
        items = [
            dict(id=str(i), source="a" if i < 3 else "b", stage="小学")
            for i in range(7)
        ]
        scores = {"0": 0, "3": 1}
        strata = {
            (source, "小学"): dict(
                screened=1, eligible=hits, timed_questions=1, output_tokens=tokens
            )
            for source, hits, tokens in [("a", 0, 100), ("b", 1, 300)]
        }
        args = (items, scores, strata, 1)
        forecast = project_remaining(*args, 3)
        self.assertTrue(forecast["target_reachable_at_pilot_rates"])
        self.assertEqual(forecast["remaining_questions_estimate"], 4)
        self.assertEqual(forecast["remaining_hours_estimate"], round(800 / 3600, 2))
        forecast = project_remaining(*args, 5)
        self.assertFalse(forecast["target_reachable_at_pilot_rates"])
        self.assertEqual(forecast["remaining_questions_estimate"], 5)

    def test_numeric_evidence_and_language(self):
        self.assertEqual(arithmetic("x=(1.2+30%)/3"), (Fraction(1, 2), True))
        self.assertEqual(arithmetic("7"), (7, False))
        for expr in ("2^1000", "x=some_label", "1//3", "99%2"):
            with self.subTest(expr=expr), self.assertRaises((SyntaxError, ValueError)):
                arithmetic(expr)
        self.assertIsNone(text_issue("小华买了三袋大米，每袋二十斤，一共多少斤？"))
        self.assertIsNotNone(text_issue("How many bags are left?"))
        self.assertIsNotNone(text_issue("求圆的面积，结果保留两位小数。"))
        self.assertEqual(source_steps("x=20*(1/5)", "原数的(1/5)是多少？"), 1)
        self.assertEqual(source_steps("x=(20+30)*25%", "求总数的25%。"), 2)

    def test_competition_requires_distinct_numeric_options(self):
        choices = [
            [dict(aoVal="A", content="$$0.5$$")],
            [dict(aoVal="B", content="$$6$$")],
        ]
        question = dict(answer_value="A", answer_option_list=choices)
        self.assertEqual(tal_numbers(question)["A"], Fraction(1, 2))
        choices[1][0]["content"] = "$$1/2$$"
        self.assertIsNone(tal_numbers(question))

    def test_split_is_reproducible_disjoint_and_not_a_training_input_leak(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            items = [
                dict(
                    id=str(i),
                    family=f"f{i}",
                    source="math",
                    stage="小学",
                    topic="计算",
                    answer=str(i),
                    problem="试求数值。",
                    reference="保密解析",
                )
                for i in range(10500)
            ]
            scores = {r["id"]: 38 for r in items}
            register_splits(out, items, scores, "[]")
            splits = json.loads((out / "splits.json").read_text())["splits"]
            self.assertEqual(splits["train"]["count"], 10000)
            self.assertEqual(splits["holdout"]["count"], 500)
            self.assertEqual(
                splits["train"]["eligible_by_decile"], [0, 0, 0, 0, 0, 10000]
            )
            with (out / "train/train.jsonl").open() as f:
                train = [json.loads(line) for line in f]
            with (out / "holdout/holdout.jsonl").open() as f:
                held = [json.loads(line) for line in f]
            self.assertFalse({r["family"] for r in train} & {r["family"] for r in held})
            self.assertNotIn("reference", train[0])
            register_splits(out, items, scores, "[]")
            self.assertEqual(
                splits, json.loads((out / "splits.json").read_text())["splits"]
            )

    def test_tutor_holdout_covers_number_changes_and_copied_stems(self):
        question = "小华从家骑车去图书馆，前半段用了二十分钟，后半段用了15分钟，他一共用了多少分钟？"
        held = HeldOut([question])
        self.assertTrue(held.contains(stem(question.replace("15", "30"))))
        self.assertTrue(held.contains(stem("请帮我解决下面的数学练习。" + question)))
        self.assertFalse(held.contains(stem("长方形的长和宽已知，请求出它的周长。")))

    def test_excludes_entire_contaminated_conversation(self):
        contexts = [
            dict(family="a", history="学生：我想先算总价。"),
            dict(family="b", history="学生：这个式子对吗？"),
            dict(family="a", history="老师：【解析】（下一题）"),
        ]
        clean, excluded = usable_contexts(contexts)
        self.assertEqual(clean, [contexts[1]])
        self.assertEqual(excluded, ["a"])

    def test_pilot_runs_64_attempts_and_reuses_them_for_formal_selection(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            candidates = [
                dict(
                    id=str(i),
                    family=f"f{i}",
                    source="example",
                    stage=s,
                    topic="数量关系",
                    problem="求苹果的总数。",
                    answer="3",
                )
                for i, s in enumerate(["小学", "初中", "小学"])
            ]
            source = out / "candidates.jsonl"
            write_rows(source, candidates)
            manifest = out / "manifest.json"
            manifest.write_text(json.dumps({"candidates_sha256": file_hash(source)}))
            vllm = Mock()
            engine = vllm.LLM.return_value
            output = SimpleNamespace(
                outputs=[SimpleNamespace(text=r"\boxed{3}")] * 38
                + [
                    SimpleNamespace(text=r"\boxed{3.0}"),
                    SimpleNamespace(text="没有写最终答案"),
                ]
                + [SimpleNamespace(text=r"\boxed{0}")] * 24
            )
            for completion in output.outputs:
                completion.token_ids = [1, 2]
            engine.generate.side_effect = [[output, output], [output]]
            args = (out, "model", "revision", 4, 1)
            with patch.dict("sys.modules", vllm=vllm):
                screen(*args, pilot_per_stratum=1)
                report = json.loads((out / "pilot-report.json").read_text())
                self.assertEqual(report["timing"]["output_tokens"], 256)
                self.assertEqual(
                    report["projection"]["remaining_questions_estimate"], 1
                )
                self.assertEqual(report["estimated_eligible_families"], 3)
                self.assertEqual(
                    report["answer_format"]["numeric_match_but_string_mismatch"], 2
                )
                self.assertEqual(report["answer_format"]["no_boxed_answer"], 2)
                screen(*args, pilot_per_stage=1)
                self.assertEqual(engine.generate.call_count, 1)
                with self.assertRaisesRegex(SystemExit, "Qualified 3 / 10500"):
                    screen(*args)
                self.assertEqual(engine.generate.call_count, 2)
                self.assertTrue(
                    all(c.kwargs["n"] == 64 for c in vllm.SamplingParams.call_args_list)
                )
                self.assertFalse((out / "train/train.jsonl").exists())
                with sqlite3.connect(out / "difficulty.sqlite") as db:
                    scores = db.execute("SELECT hits,attempts FROM scores").fetchall()
                    self.assertEqual(
                        [(hits, len(json.loads(v))) for hits, v in scores],
                        [(38, 64)] * 3,
                    )
                manifest.write_text('{"candidates_sha256": "wrong"}')
                with self.assertRaisesRegex(ValueError, "registered hash"):
                    screen(*args)
