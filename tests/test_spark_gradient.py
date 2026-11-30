import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch backend")
class GradientTests(unittest.TestCase):
    def test_actual_teacher_action_gradient_and_ties(self):
        import torch
        from spark_tutor.policy import Action, Policy, update_policy

        torch.manual_seed(17)

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding(8, 8)

            def forward(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(
                    logits=self.table(input_ids)[:, -logits_to_keep:]
                )

        policy = Policy.__new__(Policy)
        policy.model = Tiny()
        policy.device = torch.device("cpu")
        opt = torch.optim.AdamW(policy.model.parameters(), lr=0.01, weight_decay=0)
        for _ in range(2):
            trajectories = []
            before = policy.model.table.weight.detach().clone()
            for target, adv in [(4, 1), (5, -1), (4, 1), (5, -1)]:
                act = Action("hint", [0, 1, 2], [target])
                act.behavior = policy.log_probs(act, 0.8).detach().tolist()
                trajectories.append(([act], adv))
            stats = update_policy(policy, opt, trajectories)
            self.assertGreater(stats["gradient_norm"], 0)
            self.assertLess(stats["max_abs_ratio_minus_one"], 1e-6)
            after = policy.model.table.weight.detach().clone()
            self.assertFalse(torch.equal(before, after))
            self.assertTrue(torch.equal(before[:2], after[:2]))
        for acts, _ in trajectories:
            for action in acts:
                action.behavior = policy.log_probs(action, 0.8).detach().tolist()
        update_policy(policy, opt, [(acts, 0) for acts, _ in trajectories])
        self.assertTrue(torch.equal(after, policy.model.table.weight))

    def test_checkpoint_resume_matches_uninterrupted_run(self):
        import json
        from itertools import combinations
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import torch
        from spark_tutor.policy import Action, Policy
        from spark_tutor.train import run

        class Tiny(torch.nn.Embedding):
            def forward(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(
                    logits=super().forward(input_ids)[:, -logits_to_keep:]
                )

            def save_pretrained(self, p):
                p.mkdir()
                torch.save(self.state_dict(), p / "tiny.pt")

        class TinyPolicy:
            log_probs = Policy.log_probs

            def __init__(self, base, device, trainable, adapter):
                self.device = torch.device("cpu")
                self.model = Tiny(8, 8)
                if adapter:
                    self.model.load_state_dict(
                        torch.load(adapter / "tiny.pt", weights_only=True)
                    )

        def local_rollout(s, p, student, judge, seed, training):
            token = 4 + seed % 2
            a = Action("test", [2, 3], [token])
            a.behavior = p.log_probs(a, 0.8).detach().tolist()
            return {
                "scores": {"A": token - 4, "B": token - 4 + 0.25 * ((seed // 2) % 2)}
            }, [a]

        states = [{"state_id": str(i)} for i in range(8)]
        with (
            TemporaryDirectory() as tmp,
            patch("spark_tutor.policy.Policy", TinyPolicy),
            patch("spark_tutor.train.rollout", local_rollout),
        ):
            args = SimpleNamespace(
                out=Path(tmp) / "full",
                teacher="",
                arm="A",
                device="cpu",
                seed=42,
                resume=False,
                max_updates=None,
            )
            run(args, states, None, None, {"test": 1})
            args.out = Path(tmp) / "resumed"
            args.max_updates = 1
            run(args, states, None, None, {"test": 1})
            args.max_updates = None
            args.resume = True
            run(args, states, None, None, {"test": 1})

            def last(path):
                dest = Path(tmp) / path / "step-00002"
                stats = json.loads((dest / "run.json").read_text())
                self.assertEqual(stats["step"], 2)
                traces = [
                    json.loads(line)["scores"]
                    for line in (dest / "rollouts.jsonl").read_text().splitlines()
                ]
                tied = []
                for start in range(0, len(traces), 4):
                    for x, y in combinations(traces[start : start + 4], 2):
                        if x["A"] == y["A"]:
                            tied.append(x["B"] != y["B"])
                self.assertGreater(sum(tied), 0)
                self.assertEqual(
                    (stats["base_tied_pairs"], stats["ties_broken_by_U"]),
                    (len(tied), sum(tied)),
                )
                return torch.load(dest / "adapter/tiny.pt", weights_only=True)["weight"]

            self.assertTrue(torch.equal(last("full"), last("resumed")))
            with self.assertRaises(ValueError):
                run(args, states, None, None, {"test": 2})
