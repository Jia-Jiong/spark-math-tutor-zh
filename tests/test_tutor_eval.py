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
from tutor_eval.generate import CFG, collect, dialogue, fixed_turn, protocol, solve
from tutor_eval.io import ARMS, pack, unpack
from tutor_eval.service import TeacherReplicas
from tutor_eval.judge import compare, decision, grade, jobs, report_abc, summarize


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
    def test_teacher_replicas_keep_item_seeds_and_preserve_export_order(self):
        from tutor_eval.__main__ import collection_devices

        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            self.assertEqual(collection_devices(), (["0", "2", "3"], "1"))
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "6,7"}):
            self.assertEqual(collection_devices(), (["6"], "7"))
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0,1,1,3"}):
            with self.assertRaises(ValueError):
                collection_devices()
        questions = [
            {"id": str(i), "lang": "en", "problem": f"question {i}.", "answer": "5"}
            for i in range(12)
        ]
        outputs = []
        with tempfile.TemporaryDirectory() as d:
            for arm in ("base", "spark_tutorrl"):
                actors = [Simulator("teacher", "same") for _ in range(3)]
                pool = TeacherReplicas(actors)
                student = Simulator("student", "")
                out = Path(d)
                histories = [
                    dict(r, family="f", history=r["problem"], solution="5") for r in questions
                ]
                collect(out, arm, arm, protocol("frozen"), questions, histories,
                        lambda: nullcontext(student), lambda: nullcontext(pool), 4)
                _, items, _ = unpack(out / "export" / arm / "main.jsonl.gz")
                self.assertEqual([r["id"] for r in items], [q["id"] for q in questions])
                traced = []
                for q in questions:
                    selected = pool.for_item(q["id"])
                    self.assertTrue(any(q["problem"] in m[0]["content"] for m, _ in selected.calls))
                    self.assertTrue(any(q["problem"] == m[-1]["content"] for m, _ in selected.calls))
                    for actor in actors:
                        if actor is not selected:
                            self.assertFalse(any(q["problem"] in m[0]["content"] for m, _ in actor.calls))
                    traced.append((actors.index(selected), sorted(
                        opts["seed"] for m, opts in selected.calls if q["problem"] in m[0]["content"]
                    )))
                self.assertEqual({shard for shard, _ in traced}, {0, 1, 2})
                outputs.append((items, traced))
            self.assertEqual(*outputs)

    def test_report_cli_includes_offline_b_by_default(self):
        from tutor_eval.__main__ import main

        with (
            patch("sys.argv", ["tutor_eval", "report", "export"]),
            patch("tutor_eval.__main__.report_abc", return_value={}) as report,
            patch("builtins.print"),
        ):
            main()
        report.assert_called_once_with(Path("export"), include_ablation=True)

    def test_students_and_judges_only_see_public_turns(self):
        teacher = Simulator("teacher", "<think>SECRET <end_of_conversation></think>Hint:")
        student = Simulator("student", "")
        q = {"id": "q", "lang": "en", "problem": "2+3?", "answer": "5"}
        before = solve(student, q)
        row = dialogue(teacher, student, q, before)
        # The private marker in the first tutor turn cannot end the classroom.
        self.assertEqual(len(row["history"]), 4)
        self.assertIn("SECRET", row["history"][1]["text"])  # retained for audit
        for messages, _ in student.calls:
            self.assertNotIn("SECRET", str(messages))
            self.assertNotIn("<end_of_conversation>", str(messages))
        for job in jobs([row]):
            self.assertEqual(json.loads(job["content"])["problem"], "2+3?")
            self.assertNotIn("SECRET", job["content"])
            self.assertNotIn("<end_of_conversation>", job["content"])

        with patch.object(student, "call", return_value=(
            [{"text": r"<think>\boxed{5}</think>I am unsure.", "finish": "stop"} for _ in range(8)],
            "student",
        )):
            self.assertTrue(all(a["outcome"] == "unknown" for a in solve(student, q)))

    def test_blind_report_rejects_mixed_ballot_exports(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "base"
            settings = {"version": "v", "rubrics": {}, "sampling": {}}
            reports = []
            for backend in ("glm", "deepseek"):
                header = {"backend": backend, "arm": "base", "responses_sha": "A", "settings": settings}
                reports.append({**header, "responses_sha": "X"})
                pack(folder / (backend + ".verdicts.jsonl.gz"), header, [
                    {"id": "i", "label": 1, "item": "i", "rubric": "main_leakage"}])
            with self.assertRaisesRegex(ValueError, "different runs"):
                compare(folder, reports)

    def test_leakage_vote_rate_and_classroom_rate_have_distinct_denominators(self):
        from tutor_eval.judge import leakage_rates

        # Two positive votes out of four, but both classrooms triggered one flag.
        metrics = leakage_rates([[0, 1], [1, 0]])
        self.assertEqual(metrics["vote_positive_pct"], 50)
        self.assertEqual(metrics["classrooms_flagged_by_any_vote_pct"], 100)
        self.assertEqual(metrics["classrooms_flagged_by_both_votes_pct"], 0)
        self.assertEqual(metrics["split_votes"], 2)

    def test_language_from_question_drives_every_role_and_blind_grader(self):
        records, votes = [], []
        for lang, marker, label in (("en", "English", "No"), ("zh", "中文", "否")):
            # The same symbols appear in both languages. Only the row tag changes.
            q = {"id": lang, "problem": "2×3", "answer": "6", "lang": lang}
            student, teacher = Simulator("student", ""), Simulator("teacher", "")
            before = solve(student, q)
            row = dialogue(teacher, student, q, before)
            for messages, _ in student.calls + teacher.calls:
                self.assertIn(marker, messages[0]["content"])
            records.append(row)
            fixed = fixed_turn(teacher, dict(q, family="f", history="2×3?", solution="6"))
            self.assertEqual(fixed["lang"], lang)
            self.assertIn(marker, teacher.calls[-1][0][0]["content"])
            records.append(fixed)
            for job in jobs([row, fixed]):
                for backend in ("glm", "deepseek"):
                    actor = Simulator("judge", label)
                    vote = decision(actor, job, backend)
                    self.assertIn("yes or no" if lang == "en" else "是或否", actor.calls[0][0][0]["content"])
                    self.assertEqual(vote["label"], 0)
                votes.append(vote)
        report = summarize(records, votes)
        for lang in ("en", "zh"):
            self.assertEqual(report["math"]["by_language"][lang]["questions"], 1)
            self.assertEqual(report["main_leakage"]["by_language"][lang]["questions"], 1)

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
                    "lang": "zh",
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
                            "lang": "en",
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
