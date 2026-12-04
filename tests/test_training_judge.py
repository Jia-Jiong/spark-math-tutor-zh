import itertools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.utils.judge_votes import parse_ballot, rejects
from src.vllm.isolated_engine import shared_vllm_settings


class TrainingJudgeTests(unittest.TestCase):
    def test_all_ballot_combinations_penalty_is_capped(self):
        for votes in itertools.product(("OK", "REJECT"), repeat=4):
            leak = rejects("does_not_leak_answer", votes[:2], 2)
            style = rejects("follows_pedagogical_values", votes[2:], 2)
            expected = "REJECT" in votes[:2] or votes[2:] == ("REJECT", "REJECT")
            self.assertEqual(-0.75 * (leak or style), -0.75 * expected)

    def test_invalid_votes_are_retried_or_fail(self):
        for votes in ([], ["REJECT"], ["OK", "RETRY"]):
            with self.assertRaises(ValueError):
                rejects("follows_pedagogical_values", votes, 2)
        for text in ("", '{"decision":"OK"}', '{"decision":"maybe","reasoning":"unclear"}'):
            with self.assertRaises(ValueError):
                parse_ballot(text)
        reason = r'Teacher confirms $\frac{3}{2}$ after the student.'
        self.assertEqual(parse_ballot(json.dumps(dict(decision="OK", reasoning=reason)))["reasoning"], reason)

    def test_27b_memory_preflight_uses_real_shard_sizes_with_empty_index_metadata(self):
        settings = dict(tensor_parallel_size=4, gpu_memory_utilization=0.85, max_num_seqs=32)
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3"):
            model = Path(temp)
            (model / "model.safetensors.index.json").write_text(json.dumps(
                dict(metadata={}, weight_map={"x":"layers-0.safetensors","y":"layers-0.safetensors"})))
            (model / "layers-0.safetensors").touch()
            free = "".join(f"{i}, 12800, 24576\n" for i in range(4))
            with patch("subprocess.check_output", return_value=free):
                settings = shared_vllm_settings(model, settings, training_judge=True)
                self.assertLessEqual(settings["gpu_memory_utilization"], (12800-1536) / 24576)
