import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "native teacher backend")
class TeacherMirrorTests(unittest.TestCase):
    def test_repeated_parking_restores_storage_preserves_buffers_ties_and_hooks(self):
        import torch
        from src.vllm.native_spark import NativeSpark

        def replica():
            engine = NativeSpark.__new__(NativeSpark)
            engine.model = model = torch.nn.Module()
            model.model = torch.nn.Module()
            model.model.embedding = torch.nn.Embedding(3, 2)
            model.get_input_embeddings = lambda: model.model.embedding
            model.lm_head = torch.nn.Linear(2, 3, bias=False)
            model.lm_head.weight = model.model.embedding.weight
            model.model.embedding.register_buffer("position", torch.tensor(4))
            engine.placement = {"model.embedding": 0, "lm_head": 0}
            engine.sharded = engine.tied_head = True
            engine.host_weights = {}
            return engine

        engine = replica()
        layer = engine.model.model.embedding
        calls = []
        layer.register_forward_hook(lambda module, args, result: calls.append(True))
        ids = torch.tensor([0, 1])
        expected = layer(ids).detach().clone()
        engine.move_weights(to_cpu=True)
        host_ptr = layer.weight.data_ptr()
        for i in range(3):
            # Stand in for a move onto a separate device using fresh CPU storage.
            layer._apply(lambda t: t.clone())
            self.assertNotEqual(layer.weight.data_ptr(), host_ptr)
            layer.position.add_(1)
            engine.move_weights(to_cpu=True)
            self.assertEqual(layer.weight.data_ptr(), host_ptr)
            self.assertIs(engine.model.lm_head.weight, layer.weight)
            self.assertEqual(layer.position.item(), 5 + i)
            self.assertTrue(torch.equal(layer(ids), expected))
        self.assertEqual(len(calls), 4)
        next_policy = replica()
        next_policy.move_weights(to_cpu=True)
        self.assertNotEqual(next_policy.model.lm_head.weight.data_ptr(), host_ptr)

    def test_cgroup_headroom_and_unknown_fallback(self):
        from src.vllm.native_spark import _available_host_bytes

        for groups, cap, usage in [
            ("0::/job/task", "/sys/fs/cgroup/job/memory.max", "/sys/fs/cgroup/job/memory.current"),
            ("2:memory:/job/task", "/sys/fs/cgroup/memory/job/memory.limit_in_bytes",
             "/sys/fs/cgroup/memory/job/memory.usage_in_bytes"),
        ]:
            files = {"/proc/meminfo": "MemAvailable: 1000 kB", "/proc/self/cgroup": groups,
                     cap: "400000", usage: "100000"}
            with self.subTest(groups=groups), patch.object(Path, "read_text", lambda p: files[str(p)]), \
                    patch.object(Path, "is_dir", lambda p: True), \
                    patch.object(Path, "is_file", lambda p: str(p) in files):
                self.assertEqual(_available_host_bytes(), 300000)
        with patch.object(Path, "read_text", side_effect=OSError):
            self.assertEqual(_available_host_bytes(), 0)
