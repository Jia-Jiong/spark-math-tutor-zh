from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.vllm.isolated_engine import IsolatedEngine, shared_vllm_settings


class StudentReplicaTest(TestCase):
    def test_last_eight_answers_release_worker_without_parking_it_again(self):
        import textwrap

        cfg = SimpleNamespace(model_name_or_path="student", vllm=SimpleNamespace(
            number_of_gpus_per_instance=1, gpu_memory_utilization=0.325, max_length=12000,
            max_num_seqs=32, enforce_eager=True, load_and_unload=True))
        params = SimpleNamespace(n=8, temperature=0.6, top_k=50, top_p=1, max_tokens=3900)
        messages = [[{"role": "user", "content": "What is 2+2?"}]]
        with TemporaryDirectory() as tmp, patch.dict(os.environ, PYTHONPATH=tmp, CUDA_VISIBLE_DEVICES="0",
                                                     SPARK_STUDENT_REPLICAS="1", SPARK_ROLLOUT_SUBGROUP=""):
            # Use the real subprocess protocol with a CPU stand-in for the CUDA model.
            events = Path(tmp) / "events"
            (Path(tmp) / "vllm.py").write_text(textwrap.dedent(f"""
                from types import SimpleNamespace as SamplingParams
                def record(event):
                    with open({str(events)!r}, 'a') as out:
                        print(event, file=out)
                class LLM:
                    def __init__(self, **kwargs): record('load')
                    def get_tokenizer(self): return self
                    def apply_chat_template(self, *args, **kwargs): return [1]
                    def wake_up(self): record('wake')
                    def sleep(self, level): record('park')
                    def generate(self, prompts, params, **kwargs):
                        record('generate')
                        return [SamplingParams(outputs=[SamplingParams(text=str(i)) for i in range(params.n)])
                                for _ in prompts]
            """))
            engine = IsolatedEngine(sys.executable, cfg, student=True)
            try:
                engine.run_batch(messages, params)
                # A sleeping replica may be assigned zero rows in a short tail.
                empty = dict(op="generate", messages=[], params=vars(params), sleep_after=True)
                self.assertEqual(engine.call_all([empty]), [[]])
                with engine.final_generation():
                    outputs = engine.run_batch(messages, params)[0].outputs
                    self.assertEqual([o.text for o in outputs], list(map(str, range(8))))
                self.assertEqual(engine.processes, [])
                self.assertTrue(engine.sleep_after_batch)
                self.assertEqual(events.read_text().splitlines(), ["load", "generate", "park", "wake", "generate"])
                with (patch("src.vllm.rollout_cache.call_path", return_value=Path("cached")),
                      patch("src.vllm.rollout_cache.read", return_value=[[str(i) for i in range(8)]]),
                      patch.object(engine, "load", side_effect=AssertionError("Loaded during replay")),
                      engine.final_generation()):
                    cached = engine.run_batch(messages, params)[0].outputs
                    self.assertEqual([o.text for o in cached], [o.text for o in outputs])
                with self.assertRaisesRegex(RuntimeError, "cache write"), engine.final_generation():
                    engine.run_batch(messages, params)
                    raise RuntimeError("cache write")
                self.assertEqual(engine.processes, [])
                self.assertTrue(engine.sleep_after_batch)
            finally:
                engine.close()

    def test_replicas_restore_classroom_order_and_keep_eight_distinct_draws(self):
        cfg = SimpleNamespace(model_name_or_path="Qwen3.5-2B", vllm=SimpleNamespace(
            number_of_gpus_per_instance=4, gpu_memory_utilization=0.325, max_length=12000,
            max_num_seqs=32, enforce_eager=True, load_and_unload=True))
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES="0,1,2,3", SPARK_STUDENT_REPLICAS="2"):
            engine = IsolatedEngine("python", cfg, disable_thinking=True, student=True)
        self.assertEqual((engine.replicas, engine.shards, engine.settings["tensor_parallel_size"]), (2, 2, 2))
        messages = [[{"role": "user", "content": prompt}] for prompt in ("xx", "y", "zzz")]

        def generate(requests):
            seeds = [seed for req in requests for seed in req["prompt_seeds"]]
            self.assertEqual(len(set(seeds)), 3)
            return [[[msg[0]["content"] + str(i) for i in range(8)] for msg in req["messages"]]
                    for req in requests]

        with patch.object(engine, "call_all", side_effect=generate):
            outputs = engine.generate_groups(messages, {"n": 8}, Path("cached"))
        self.assertEqual(outputs, [[m[0]["content"] + str(i) for i in range(8)] for m in messages])

    def test_subgroup_respects_free_memory_on_its_own_devices(self):
        cfg = dict(gpu_memory_utilization=0.325, max_num_seqs=32)
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES="2,3", SPARK_ROLLOUT_SUBGROUP="1"), \
                patch("subprocess.check_output", return_value="2, 7500, 24576\n3, 7800, 24576\n"):
            guarded = shared_vllm_settings("Qwen3.5-2B", cfg)
            self.assertLessEqual(guarded["gpu_memory_utilization"], (7500-1536)/24576)
