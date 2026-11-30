import unittest
from unittest.mock import patch

from prepare_scale_math import bank_items, boxed_answers, cmid_items
from register_scale import lock_bank, reviewed_pool, run_states
from spark_tutor.train import update_bounds


class ScaleTests(unittest.TestCase):
    def test_chinese_targets_and_reference_extraction(self):
        records = [
            {
                "id": "1",
                "query": "已知一个等差数列，求公差。",
                "response": r"计算后得到 \boxed{\frac{1}{2}}",
            },
            {
                "id": "2",
                "query": "如图所示，求这个函数的最小值。",
                "response": r"\boxed{3}",
            },
            {
                "id": "3",
                "query": "求这个数列的公差。",
                "response": r"\boxed{2} 或 \boxed{3}",
            },
            {"id": "4", "query": "Find the function zero.", "response": r"\boxed{3}"},
            {"id": "5", "query": "求椭圆的离心率。", "response": r"\boxed{\sqrt{2}/2}"},
            {"id": "6", "query": "写出椭圆的方程。", "response": r"\boxed{x^2+y^2=1}"},
        ]
        with patch("prepare_scale_math.rows", return_value=records):
            got = list(cmid_items(None))
        self.assertEqual(
            [(r["id"], r["answer"]) for r in got],
            [("cmid:1", "1/2"), ("cmid:5", r"\sqrt{2}/2")],
        )
        self.assertEqual(boxed_answers(r"\boxed{2^{3}}"), ["2^{3}"])

    def test_static_review_exclusions_preserve_order_and_reject_unknown_ids(self):
        qs = [{"id": str(i)} for i in range(4)]
        self.assertEqual(
            list(reviewed_pool(qs, [{"id": "2", "reason": "题干缺失"}])),
            [qs[0], qs[1], qs[3]],
        )
        with self.assertRaisesRegex(ValueError, "unknown"):
            list(reviewed_pool(qs, [{"id": "7", "reason": "超纲"}]))

    def test_bank_confirms_topic_from_stem_and_quarantines_broken_latex(self):
        import json
        from unittest.mock import Mock

        q = dict(
            id=1,
            stem=[{"t": "text", "c": "求该函数的零点。"}],
            knowledge_tags=["函数"],
            answer=[{"t": "latex", "c": "2"}],
            qtype="填空",
            options=[],
            year=2022,
            paper_name="甲",
            paper_id=5,
            seq=1,
        )
        data = [
            q,
            dict(q, id=2, stem=[{"t": "text", "c": "求三棱柱的体积。"}]),
            dict(q, id=3, answer=[{"t": "latex", "c": r"\frac{1}\{2\}"}]),
        ]
        file = Mock()
        file.read_text.return_value = json.dumps(data)
        self.assertEqual(
            [r["split"] for r in bank_items(file)],
            ["test", "external_reserve", "external_reserve"],
        )

    def test_bank_counts_distinct_qualified_families_and_rejects_bad_trials(self):
        questions = [
            dict(
                id=str(i),
                family=str(i),
                question="题",
                answer="3",
                solution="解",
                topic="函数",
                split="train",
            )
            for i in range(4)
        ]

        def screen(q, hits):
            return dict(
                q,
                teacher_ok=1,
                qualified=1 <= hits <= 38,
                trials=64,
                hits=hits,
                attempts=[dict(seed=i, correct=int(i < hits)) for i in range(64)],
                student_model="s",
                judge_model="j",
                screen_seed=42,
                screen_protocol=dict(student="s", judge="j", teacher_base="t"),
            )

        screened = [screen(q, h) for q, h in zip(questions, (0, 38, 39, 1))]
        bank = lock_bank(questions, screened, target=2)
        self.assertEqual({r["id"] for r in bank}, {"1", "3"})
        with self.assertRaisesRegex(ValueError, "qualified families"):
            lock_bank(questions, screened, target=3)
        with self.assertRaisesRegex(ValueError, "64-sample"):
            lock_bank(questions, [dict(screened[0], trials=8)], target=1)
        with self.assertRaisesRegex(ValueError, "Mixed"):
            lock_bank(
                questions, [screened[0], dict(screened[1], screen_seed=1)], target=1
            )
        drafts = [
            dict(q, kind=kind, step="待求步骤", draft="我卡住了", selected=True)
            for q in bank
            for kind in ("progress", "stuck")
        ]
        paired = run_states(bank, drafts, target=2, bank_size=2)
        self.assertEqual([r["kind"] for r in paired], ["stuck", "progress"] * 2)
        with self.assertRaisesRegex(ValueError, "complete families"):
            run_states(bank, drafts[:-1], target=2, bank_size=2)

    def test_2000_families_have_300_updates_without_lost_or_split_families(self):
        states = [
            dict(
                family=str(i),
                kind=kind,
                split="train",
                qualified=True,
                trials=64,
                bank_digest="bank",
            )
            for i in range(2000)
            for kind in ("stuck", "progress")
        ]
        schedule = update_bounds(states, True)
        self.assertEqual(len(schedule), 300)
        self.assertEqual(
            [i for start, end in schedule for i in range(start, end)], list(range(4000))
        )
        self.assertTrue(
            all(
                start % 2 == end % 2 == 0 and end - start in (12, 14)
                for start, end in schedule
            )
        )
        self.assertEqual(sum((end - start) * 4 for start, end in schedule), 16000)
        with self.assertRaises(ValueError):
            update_bounds(states[:-2], True)
        states[-1]["bank_digest"] = "other"
        with self.assertRaises(ValueError):
            update_bounds(states, True)
