from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.vllm.isolated_engine import IsolatedEngine, shared_vllm_settings


class StudentReplicaTest(TestCase):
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
