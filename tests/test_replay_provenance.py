import json
from pathlib import Path
import tempfile
import unittest

from src.utils.answers import check_equal
from src.vllm.rollout_cache import archived_replay_calls, completed_replay_source, digest


class ReplayProvenanceTests(unittest.TestCase):
    def test_training_rewards_for_explicit_percent_and_grouped_thousands(self):
        for value in ["25%", r"25\%", r"$25\%$", r"\frac{1}{4}"]:
            self.assertTrue(check_equal("1/4", value), value)
        self.assertTrue(check_equal("1000.25", "1,000.25"))
        for bad in ["25", "25%%", r"25\% points", "2,5.0%", "2⁵%"]:
            self.assertFalse(check_equal("1/4", bad), bad)
        self.assertFalse(check_equal("1250", "12,50"))

    def test_only_the_committed_c_calls_are_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp)
            root = arm / "rollout-cache" / "checkpoint-0"
            expected = {"question_order": "same", "post_attempts": 8}
            for key in ["a" * 64, "b" * 64]:
                folder = root / key
                folder.mkdir(parents=True)
                (folder / "identity.json").write_text(json.dumps(dict(expected, key=key)))
            chosen = root / ("b" * 64)
            paths = {role: [f"{role}-001-{'c' * 64}.json.gz"] for role in ["teacher", "student"]}
            (chosen / "replay-calls.json").write_text(json.dumps(paths))
            (chosen / f"teacher-001-{'d' * 64}.json.gz").touch()  # abandoned attempt
            ids = [f"{chosen.name}:{i}" for i in range(2)]
            with self.assertRaisesRegex(ValueError, "unordered"):
                completed_replay_source(arm, 0, ids[::-1], [[1], [2]])
            source = completed_replay_source(arm, 0, ids, [[1], [2]])
            with self.assertRaisesRegex(ValueError, "no completed"):
                archived_replay_calls(arm, 0, expected)
            update = arm / "curve" / "000001.json"
            update.parent.mkdir()
            update.write_text(json.dumps({"c_classroom": source}))
            folder, calls, token_hash = archived_replay_calls(arm, 0, expected)
            self.assertEqual(folder, chosen)
            self.assertEqual([p.name for p in calls['teacher']], paths['teacher'])
            self.assertEqual(token_hash, digest([[1], [2]]))
            source['calls']['student'].clear()
            update.write_text(json.dumps({"c_classroom": source}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                archived_replay_calls(arm, 0, expected)
            update.write_text("{}")  # ambiguous legacy catalogs fail closed
            with self.assertRaisesRegex(ValueError, "Expected one completed"):
                archived_replay_calls(arm, 0, expected)
