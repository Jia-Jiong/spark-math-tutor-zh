import json
from pathlib import Path
import tempfile
import unittest

from scripts.formal_recovery import bind_run


class FormalRunBindingTests(unittest.TestCase):
    def make_checkout(self, run):
        code = run / 'code'
        code.mkdir(parents=True)
        (code / 'train_rl.py').write_text('loss = 1')
        return code

    def test_restart_same_algorithm_and_keep_old_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            code = self.make_checkout(run)
            bind_run(run, code)
            mark = run / 'cab-protocol.json'
            sealed = json.loads(mark.read_text())
            (run / 'spark_tutorrl.finished').touch()
            (code / 'README.md').write_text('reworded')
            bind_run(run, code)
            (code / 'train_rl.py').write_text('loss = 2')
            with self.assertRaisesRegex(ValueError, 'algorithm'):
                bind_run(run, code)
            self.assertEqual(json.loads(mark.read_text()), sealed)
            self.assertTrue((run / 'spark_tutorrl.finished').is_file())

    def test_legacy_artifacts_cannot_initialize_new_protocol(self):
        for output in ['code/checkpoints/spark_tutorrl/checkpoint-2/.complete',
                       'code/checkpoints/spark_grpo_zero/evaluated-training.json',
                       'tutor-evaluation/export/base/main.jsonl.gz', 'offline-b.finished']:
            with self.subTest(output=output), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                code = self.make_checkout(run)
                old = run / output
                old.parent.mkdir(parents=True, exist_ok=True)
                old.write_text('original')
                with self.assertRaisesRegex(ValueError, 'Older unversioned'):
                    bind_run(run, code)
                self.assertEqual(old.read_text(), 'original')
                self.assertFalse((run / 'cab-protocol.json').exists())
