import json
from datetime import datetime
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from spark_tutor.io import write_rows
from tutorrl_zh_data import ROOT, file_hash
from tutorrl_zh_fast import gpu_summary


class FourGPUFastTest(unittest.TestCase):
    def test_per_card_telemetry_excludes_startup_and_handles_missing_samples(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "gpu.csv"
            log.write_text(
                "timestamp,index,uuid,utilization,used,total\n"
                "2026/11/30 01:00:00.000,0,GPU-a,0,0,24564\n"
                "2026/11/30 01:00:02.000,0,GPU-a,95,23040,24564\n"
                "2026/11/30 01:00:04.000,0,GPU-a,85,23050,24564\n"
                "2026/11/30 01:00:04.000,1,GPU-b,99,23020,24564\n"
                "2026/11/30 01:00:04.000,2,GPU-c,N/A,N/A,N/A\n"
            )
            start = datetime(2026, 11, 30, 1).timestamp()
            cards = gpu_summary(log, start + 1, start + 5)
            self.assertEqual(cards["GPU-a"]["mean_gpu_util_percent"], 90)
            self.assertEqual(cards["GPU-a"]["peak_used_mib"], 23050)
            self.assertEqual(cards["GPU-b"]["mean_gpu_util_percent"], 99)
            self.assertNotIn("GPU-c", cards)

    def test_rolling_workers_stop_only_certain_rejections_and_resume(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            package = out / "vllm"
            package.mkdir()
            (package / "sampling_params.py").write_text(
                "class RequestOutputKind: FINAL_ONLY = 2\n"
            )
            (package / "__init__.py").write_text(r"""
import asyncio, os
from pathlib import Path
from types import SimpleNamespace
from tutorrl_zh_screen import row_seed

SamplingParams = AsyncEngineArgs = SimpleNamespace
class AsyncLLMEngine:
    @classmethod
    def from_engine_args(cls, config):
        assert config.gpu_memory_utilization == 0.94 and config.max_num_seqs == 128
        device = os.environ["CUDA_VISIBLE_DEVICES"]
        (Path(__file__).parent / ("gpu-" + device)).touch()
        return cls()
    def get_tokenizer(self):
        return self
    def apply_chat_template(self, messages, **opts):
        assert "绝密" not in str(messages)
        return [1,2]
    async def generate(self, prompt, params, request_id):
        row, offset = request_id.split("/")
        offset = int(offset)
        assert params.seed == row_seed(row) + offset and params.max_tokens == 3900
        assert (offset, params.n) in [(0,48),(48,16)]
        # Row 4 first reaches the easy cutoff during the second pass.
        correct = [0,1,38,39,39,64][int(row)%6]
        shift = int(int(row)%6 == 4) * 16
        await asyncio.sleep(0.002)
        outputs = [SimpleNamespace(text=r"\boxed{绝密}" if shift <= i < shift + correct
                                         else r"\boxed{0}", token_ids=[1,2])
                   for i in range(offset,offset+params.n)]
        yield SimpleNamespace(finished=True,outputs=outputs)
    def shutdown(self):
        pass
""")
            data = [
                dict(
                    id=str(i),
                    source="题库",
                    stage="初中",
                    problem="中文题面",
                    answer="绝密",
                )
                for i in range(24)
            ]
            bank = out / "candidates.jsonl"
            write_rows(bank, data)
            (out / "manifest.json").write_text(
                json.dumps(dict(candidates_sha256=file_hash(bank)))
            )
            cmd = [
                sys.executable,
                str(ROOT / "tutorrl_zh_data.py"),
                "screen",
                "--fast",
                "--replicas",
                "4",
                "--out",
                tmp,
                "--pilot-per-stratum",
                "24",
            ]
            env = dict(os.environ, PYTHONPATH=tmp, CUDA_VISIBLE_DEVICES="3,5,6,7")
            for cached in (False, True):
                subprocess.run(
                    cmd, env=env, capture_output=True, text=True, check=True, timeout=40
                )
                report = json.loads((out / "pilot-report.json").read_text())
                self.assertEqual(report["timing_from_previous_run"], cached)
                self.assertEqual(report["answer_format"]["skipped_attempts"], 128)
            self.assertEqual(len(list(package.glob("gpu-*"))), 4)
            with sqlite3.connect(out / "difficulty.sqlite") as db:
                results = db.execute("SELECT id,hits,attempts FROM scores").fetchall()
            self.assertEqual(len(results), 24)
            for row_id, hits, answers in results:
                index = int(row_id) % 6
                self.assertEqual(hits, [0, 1, 38, 39, 39, 48][index])
                self.assertEqual(
                    len(json.loads(answers)), 48 if index in (3, 5) else 64
                )
