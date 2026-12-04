import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tutor_eval.bench_tasks import DIMS, TASKS
from tutor_eval.io import unpack
from tutor_eval.judge import grade
from tutor_eval.service import TeacherReplicas
from tutor_eval.teacher_benches import collect, score_math


class ToyActor:
    url = "https://offline.invalid"

    def __init__(self, judge=False):
        self.calls = []
        self.judge = judge

    def call(self, messages, **settings):
        self.calls.append(messages)
        assert "DO_NOT_SHOW" not in str(messages)
        text = (
            json.dumps(
                {
                    "label": "To some extent",
                    "evidence": "Can you try grouping the terms?",
                }
            )
            if self.judge
            else "Can you try grouping the terms?"
        )
        return [{"text": text, "finish": "stop"}], "toy"


class TestTeacherBenchmarks(unittest.TestCase):
    def test_generation_reward_ties_resume_and_paired_ratings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            assets = {
                "mrbench": out / "test.json",
                "evalkit": out,
                "mathtutorbench": out,
                "ped_rm": out,
            }
            assets["mrbench"].write_text(
                json.dumps(
                    [
                        {
                            "conversation_id": str(i),
                            "conversation_history": f"Student: q{i}?",
                            "tutor_responses": {"t": {"response": "DO_NOT_SHOW"}},
                        }
                        for i in range(191)
                    ]
                )
            )

            def fake_math(name, _upstream):
                return [
                    {
                        "id": name + str(i),
                        "problem": "q0?",
                        "prompt": "Give a hint",
                        "stop": ["Student:"],
                        "reference_solution": "DO_NOT_SHOW",
                        "ground_truth_response": {"text": "DO_NOT_SHOW"},
                        "dialog_history": [],
                    }
                    for i in range(2)
                ]

            rubrics = {d: {"question": d, "labels": {}} for d in DIMS}
            replicas = [ToyActor() for _ in range(3)]
            teacher = TeacherReplicas(replicas)
            train = out / "train.jsonl"
            train.write_text(json.dumps({"id": "train1", "problem": "q0?"}) + "\n")
            with (
                patch("tutor_eval.teacher_benches.math_items", side_effect=fake_math),
                patch("tutor_eval.teacher_benches.mr_rubrics", return_value=rubrics),
            ):
                collect(out, "base", "ckpt", assets, lambda: teacher, 2, True, train)
                collect(
                    out,
                    "base",
                    "ckpt",
                    assets,
                    lambda: self.fail("Reloaded Spark on resume"),
                    2,
                    True,
                    train,
                )
            self.assertEqual(sum(len(replica.calls) for replica in replicas), 2 + 2 * len(TASKS))
            for i in range(2):
                selected = teacher.for_item(str(i))
                self.assertIn(
                    f"Student: q{i}?", [messages[-1]["content"] for messages in selected.calls]
                )
            self.assertTrue(all(replica.calls for replica in replicas))

            class Pair:
                def _format_conversation(self, row, text):
                    return [row["problem"], text]

            scores = []

            class Reward:
                def __init__(self, path):
                    pass

                def get_scores(self, rows):
                    scores.extend(rows)
                    return [0.7] * len(rows)  # Strict greater-than, even for a tie.

            official = SimpleNamespace(RewardModel=Reward, PreferenceDataLoader=Pair)
            folder = out / "export/base"
            with patch(
                "tutor_eval.teacher_benches.source_module", return_value=official
            ):
                for _ in range(2):
                    score_math(folder / "mathtutorbench.jsonl.gz", out, assets)
            self.assertEqual(len(scores), 2)
            m = json.loads((folder / "mathtutorbench.report.json").read_text())
            self.assertTrue(all(t["win_rate"] == 0 for t in m["tasks"].values()))
            for backend in ("deepseek", "glm"):
                judge = ToyActor(True)
                for _ in range(2):
                    grade(folder / "mrbench.jsonl.gz", out, backend, judge, "model", 2)
                self.assertEqual(len(judge.calls), 2 * len(DIMS))
                for _, msg in judge.calls:
                    self.assertEqual(
                        set(json.loads(msg["content"])),
                        {"conversation_history", "candidate_tutor_reply"},
                    )
                header, rows, _ = unpack(
                    folder / f"mrbench.{backend}.verdicts.jsonl.gz"
                )
                self.assertEqual(header["exact_train_overlap_positions"], 1)
                self.assertTrue(all(r["label"] == "To some extent" for r in rows))
                self.assertEqual(len(rows), 8)
