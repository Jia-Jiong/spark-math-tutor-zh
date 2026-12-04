import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch backend")
class GroupedKVTest(unittest.TestCase):
    def test_rotary_reuses_only_frequencies_and_preserves_each_position(self):
        import torch
        from src.vllm.spark_prefill import _cache_rope_frequencies

        def reference(positions, head_dim, theta, factor, device):
            width = int(head_dim * factor)
            frequencies = 1 / (theta ** (torch.arange(0, width, 2).float() / width))
            angles = torch.outer(positions.to(device=device, dtype=torch.float32), frequencies.to(device))
            angles = torch.cat([angles, angles], dim=-1)
            return angles.cos(), angles.sin()

        compute = _cache_rope_frequencies(reference)
        positions = [torch.tensor([0, 17, 1200]), torch.tensor([1201]), torch.tensor([13901])]
        variants = [(10000.0, 1.0), (1000000.0, 0.5)]
        expected = [reference(pos, 64, theta, factor, "cpu")
                    for pos in positions for theta, factor in variants]
        with torch.inference_mode(), patch.object(torch, "arange", wraps=torch.arange) as arange:
            actual = [compute(pos, 64, theta, factor, device="cpu")
                      for pos in positions for theta, factor in variants]
            self.assertEqual(arange.call_count, 2)
        for tables, wanted in zip(actual, expected):
            for table, target in zip(tables, wanted):
                torch.testing.assert_close(table, target, rtol=0, atol=0)

    def test_full_key_axis_and_mask_preserved_with_one_expansion_per_tensor(self):
        import torch
        from src.vllm.spark_prefill import _bounded_eager

        copies = []
        def repeat(tensor, groups):
            if groups == 1:
                return tensor
            copies.append(tensor.shape)
            return tensor.repeat_interleave(groups, dim=1)

        def eager(module, q, k, v, attention_mask=None):
            k = repeat(k, module.num_key_value_groups)
            v = repeat(v, module.num_key_value_groups)
            weights = (q @ k.transpose(-1, -2)) / q.size(-1)**.5
            if attention_mask is not None:
                weights = weights + attention_mask
            weights = weights.softmax(-1, dtype=torch.float32).to(q.dtype)
            return weights @ v, weights

        torch.manual_seed(14)
        module = SimpleNamespace(_spark_prefill_only=True, num_key_value_groups=2, training=False)
        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn(2, 4, 8, 4).to(dtype)
            k = torch.randn(2, 2, 10, 4).to(dtype)
            v = torch.randn_like(k)
            for mask in (None, torch.randn(2, 1, 1, 10).to(dtype), torch.randn(2, 1, 8, 10).to(dtype)):
                with torch.inference_mode():
                    dense, _ = eager(module, q, k, v, mask)
                    copies.clear()
                    output, weights = _bounded_eager(eager, repeat, 1)(module, q, k, v, attention_mask=mask)
                    torch.testing.assert_close(output, dense)
                    self.assertIsNone(weights)
                    self.assertEqual(len(copies), 2)
                    # Single-token decoding stays on the released, untiled implementation.
                    _, weights = _bounded_eager(eager, repeat, 1)(module, q[:, :, :1], k, v)
                    self.assertIsNotNone(weights)
