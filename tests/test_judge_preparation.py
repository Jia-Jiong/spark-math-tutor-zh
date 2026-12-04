import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import Mock, patch

from src.utils.training_judge import REPO, background_judge, prepare_files, provision


class JudgePreparationTests(unittest.TestCase):
    def test_download_resumes_staging_before_atomic_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "judge"
            calls = []
            def fetch(repo, *, revision, local_dir):
                self.assertFalse(target.exists())
                self.assertEqual((repo, revision), (REPO, "fixed"))
                stage = Path(local_dir)
                if not calls:
                    stage.mkdir()
                    (stage / "first").write_bytes(b"first")
                    calls.append(stage)
                    raise TimeoutError("transient")
                self.assertEqual(stage, calls[0])
                self.assertEqual((stage / "first").read_bytes(), b"first")
                (stage / "second").write_bytes(b"second")

            with patch("src.utils.training_judge.cached_snapshot", return_value=None), \
                 patch("src.utils.training_judge.time.sleep"), \
                 patch("src.utils.training_judge.verify_weights") as verify, \
                 patch("src.vllm.rollout_cache.fingerprint_model", return_value="f" * 64) as fingerprint:
                self.assertEqual(prepare_files(target, "fixed", fetch), "f" * 64)
                verify.assert_called_once_with(calls[0])
                fingerprint.assert_called_once_with(calls[0], verify_training_judge=True)
                self.assertEqual((target / "second").read_bytes(), b"second")

    def test_verified_ready_and_failure_status_do_not_change_run_identity(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules, huggingface_hub=Mock()), \
             patch("src.utils.training_judge.prepare_files", return_value="f" * 64):
            root = Path(tmp)
            record, status = root / "record.json", root / "status.json"
            with patch("src.utils.training_judge.runtime", return_value={"vllm": "fixed"}):
                provision(root, "revision", record, status, "python")
            ready = json.loads(status.read_text())
            self.assertEqual((ready["state"], ready["fingerprint"]), ("ready", "f" * 64))
            old_meta = record.read_bytes()
            with patch("src.utils.training_judge.runtime", return_value={"vllm": "changed"}):
                with self.assertRaisesRegex(ValueError, "different training judge"):
                    provision(root, "revision", record, status, "python")
            self.assertEqual(json.loads(status.read_text())["state"], "failed")
            self.assertEqual(record.read_bytes(), old_meta)

    def test_existing_weights_never_fetch_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "judge"
            target.mkdir()
            (target / "keep").write_text("original")
            fetch = Mock(side_effect=AssertionError("network read"))
            with self.assertRaises(FileNotFoundError):
                prepare_files(target, "fixed", fetch)
            self.assertEqual((target / "keep").read_text(), "original")
            with patch("src.utils.training_judge.verify_weights"), \
                 patch("src.vllm.rollout_cache.fingerprint_model", return_value="f" * 64):
                self.assertEqual(prepare_files(target, "fixed", fetch), "f" * 64)
            fetch.assert_not_called()

    def test_reuses_verified_hub_snapshot_without_copying_weight_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            hub.mkdir()
            (hub / "shard.safetensors").write_text("verified")
            target = Path(tmp) / "judge"
            target.mkdir()
            with patch("src.utils.training_judge.cached_snapshot", return_value=hub), \
                 patch("src.vllm.rollout_cache.fingerprint_model", return_value="f" * 64):
                fetch = Mock(side_effect=AssertionError("network read"))
                prepare_files(target, "fixed", fetch)
                fetch.assert_not_called()
            self.assertTrue((target / "shard.safetensors").samefile(hub / "shard.safetensors"))

    def test_first_class_can_start_before_cpu_worker_finishes_and_stop_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "judge-python"
            worker.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""
                import os, sys, json, time
                from pathlib import Path
                status = Path(sys.argv[-2])
                marker = status.with_suffix(".tmp")
                marker.write_text(json.dumps(dict(state="preparing", prep_pid=os.getpid(),
                                                  visible=os.environ["CUDA_VISIBLE_DEVICES"])))
                marker.replace(status)
                time.sleep(120)
            """))
            worker.chmod(0o755)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3", TUTORRL_ROLLOUT_PYTHON=str(worker))
            record = root / "run/training-judge.json"
            with background_judge(env, root, "fixed", record):
                status = Path(env["SPARK_JUDGE_PREP_STATUS"])
                pending = json.loads(status.read_text())
                self.assertEqual((pending["state"], pending["visible"]), ("preparing", ""))
                self.assertFalse(record.exists())
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
            self.assertFalse(status.exists())
            with self.assertRaises(ProcessLookupError):
                os.kill(pending["prep_pid"], 0)


if __name__ == "__main__":
    unittest.main()
