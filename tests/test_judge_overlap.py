import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.vllm.isolated_engine import await_judge_weights
from src.vllm.rollout_cache import CURRENT, call_path, completed_replay_source, pinned_judge_release, training_batch


class JudgeOverlapTests(unittest.TestCase):
    def test_only_first_ballot_waits_for_matching_verified_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = Path(tmp) / "prep.json"
            model = Path(tmp) / "judge"
            row = dict(pinned_judge_release(), local_path=str(model), state="preparing", prep_pid=os.getpid())
            status.write_text(json.dumps(row))
            ready = dict(row, state="ready", fingerprint="a" * 64)
            with patch("src.vllm.isolated_engine.time.sleep", side_effect=lambda _: status.write_text(json.dumps(ready))) as sleep:
                self.assertEqual(await_judge_weights(status, model), ready["fingerprint"])
                sleep.assert_called_once()
            status.write_text(json.dumps(dict(row, state="failed", error="network offline")))
            with self.assertRaisesRegex(RuntimeError, "network offline"):
                await_judge_weights(status, model)
            status.write_text(json.dumps(dict(ready, revision="other")))
            with self.assertRaisesRegex(RuntimeError, "different release"):
                await_judge_weights(status, model)

    def test_cache_keys_exist_before_download_and_survive_its_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = root / "spark_tutorrl"
            policy = arm / "policy" / "checkpoint-0"
            policy.mkdir(parents=True)
            (arm / "evaluated-train.sha256").write_text("train")
            def actor(name):
                return SimpleNamespace(base=str(root / name), settings={"tensor_parallel_size": 4},
                                       disable_thinking=True, replicas=1, shards=1)
            teacher, student, judge = (actor(name) for name in ("teacher", "student", "judge"))
            teacher.policy_dir = policy.parent
            teacher.model_path = lambda: str(policy)
            klass = SimpleNamespace(teacher_model=teacher, student_model=student, judge_model=judge,
                                    generation_cfg=SimpleNamespace(unanimous_style=True, number_student_attempts=8))
            def model_hash(path, **_):
                self.assertNotEqual(str(path), judge.base, "first rollout must not touch judge weights")
                return str(path)
            env = dict(SPARK_FORMAL_RESUME="1", SPARK_JUDGE_PREP_STATUS="one-run", TUTORRL_ZH_TRAIN_DIR=tmp)
            def paths():
                with training_batch(klass, ["p"], ["42"], {}, ["en"]) as key:
                    return key, call_path(teacher, ["question"], {"n": 1}), call_path(student, ["final"], {"n": 8})
            with patch.dict(os.environ, env), patch("src.vllm.rollout_cache.fingerprint_model", side_effect=model_hash), \
                    patch("src.vllm.rollout_cache.training_pairs", return_value={("p", "42", "en")}), \
                    patch("src.vllm.rollout_cache.prompt_revision", return_value="templates"):
                before = paths()
                Path(judge.base).mkdir()
                self.assertEqual(before, paths())
                key, teacher_call, student_call = before
                source = completed_replay_source(arm, 0, [f"{key}:0"], [[1, 2]])
                self.assertEqual(source["calls"], {"teacher": [teacher_call.name], "student": [student_call.name]})
            def ballot(fingerprint):
                token = CURRENT.set((root, {id(judge): "judge"}, Counter()))
                try:
                    return call_path(judge, ["same transcript"], {"n": 2}, verified_judge=fingerprint)
                finally:
                    CURRENT.reset(token)
            self.assertNotEqual(ballot("a"*64), ballot("b"*64))
