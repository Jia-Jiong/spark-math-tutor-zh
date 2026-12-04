import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
                     "requires the native Spark generation dependencies")
class BenchmarkStopTests(unittest.TestCase):
    def test_per_reply_stops_ignore_prompt_and_preserve_visible_prefix(self):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, StopStringCriteria, StoppingCriteriaList
        from src.vllm.native_spark import GeneratedTextStop

        alphabet = pre_tokenizers.ByteLevel.alphabet()
        raw = Tokenizer(models.BPE({symbol: i for i, symbol in enumerate(alphabet)}, []))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw)
        stops = ["Student:", "\n\n", "Teacher:"]
        prompt = tok.encode("Student: ... Teacher")
        criteria = StoppingCriteriaList([GeneratedTextStop(StopStringCriteria(tok, stops), len(prompt))])
        for finals in ((": keep going", "end here\n\n"), ("Stop Teacher:", "Try Student:")):
            sequences = [tok.encode(f) for f in finals]
            found = [None, None]
            for n in range(1, max(map(len, sequences)) + 1):
                batch = torch.tensor([prompt + (seq + [tok.encode("x")[0]] * n)[:n] for seq in sequences])
                for i, done in enumerate(criteria(batch, None).tolist()):
                    if done and found[i] is None:
                        found[i] = tok.decode(sequences[i][:n])
            for text, matched in zip(finals, found):
                cutoff = min((text.index(s) for s in stops if s in text), default=None)
                if cutoff is None:
                    self.assertIsNone(matched)
                else:
                    self.assertEqual(min(matched.index(s) for s in stops if s in matched), cutoff)
                    self.assertTrue(any(matched.endswith(s) for s in stops))
