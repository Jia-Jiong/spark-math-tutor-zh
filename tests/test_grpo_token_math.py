import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch backend")
class TokenMathTests(unittest.TestCase):
    def test_sparse_teacher_head_matches_full_projection_and_context_gradients(self):
        import torch
        from torch import nn
        from src.grpo.spark_logps import spark_token_logps

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(19, 5)

            def forward(self, input_ids, attention_mask, use_cache):
                emb = self.embedding(input_ids)
                # Each selected prediction depends on all preceding visible roles.
                states = (emb * attention_mask.unsqueeze(-1)).cumsum(1).tanh()
                return SimpleNamespace(last_hidden_state=states)

        torch.manual_seed(73)
        spark = SimpleNamespace(model=Backbone())
        ids = torch.randint(19, (2, 160))
        attention = torch.ones_like(ids)
        attention[1, -27:] = 0
        teacher = (ids[:, 1:] % 3 != 0) & attention[:, 1:].bool()
        weight = spark.model.embedding.weight
        dense = spark_token_logps(spark, .8, ids, attention, 159)
        dense_grad, = torch.autograd.grad(dense[teacher].mean(), weight)
        sparse = spark_token_logps(spark, .8, ids, attention, 159, teacher)
        sparse_grad, = torch.autograd.grad(sparse[teacher].mean(), weight)
        torch.testing.assert_close(sparse[teacher], dense[teacher])
        torch.testing.assert_close(sparse_grad, dense_grad)
        self.assertEqual(sparse[~teacher].count_nonzero().item(), 0)
        with torch.no_grad():
            # Reference/old policy can score one row at a time.
            rows = [
                spark_token_logps(spark, .8, ids[i:i+1], attention[i:i+1], 159, teacher[i:i+1])
                for i in range(len(ids))
            ]
            torch.testing.assert_close(torch.cat(rows), sparse)

    def test_ppo_clips_only_on_gradient_plateau_and_kl_is_stable(self):
        import torch
        from src.grpo.surrogate import grpo_token_terms

        # For positive A, clip a very high ratio. For negative A, clip a very low ratio.
        logp = torch.tensor([[1.5, .5, 1.], [1.5, .5, 1.]]).log().requires_grad_()
        loss, kl, clipped = grpo_token_terms(
            logp, torch.zeros_like(logp), logp.detach(),
            torch.tensor([1., -1.]), .2, .2, .04,
        )
        self.assertEqual(clipped.tolist(), [[True, False, False], [False, True, False]])
        loss.sum().backward()
        self.assertEqual(logp.grad.eq(0).tolist(), clipped.tolist())
        self.assertEqual(kl.count_nonzero().item(), 0)
        _, _, asymmetric = grpo_token_terms(
            logp, torch.zeros_like(logp), None,
            torch.tensor([1., -1.]), .2, .6, 0.,
        )
        self.assertEqual(asymmetric.tolist(), [[False, False, False], [False, True, False]])
        # At small deltas exp(delta)-1-delta in BF16 can round away the KL.
        _, kl, _ = grpo_token_terms(
            torch.zeros((1, 1), dtype=torch.bfloat16), torch.zeros(1, 1),
            torch.tensor([[0.001]], dtype=torch.bfloat16), torch.ones(1), .2, .2, .04,
        )
        self.assertEqual(kl.dtype, torch.float32)
        self.assertAlmostEqual(kl.item(), 5e-7, delta=5e-9)

    def test_length_mask_keeps_eos_when_eos_equals_pad(self):
        import torch
        from src.grpo.surrogate import right_padded_attention

        ids = torch.tensor([[1, 0, 2, 0], [1, 0, 0, 0]])
        lengths = torch.tensor([4, 2])
        self.assertEqual(right_padded_attention(lengths, ids.size(1)).tolist(),
                         [[1, 1, 1, 1], [1, 1, 0, 0]])
