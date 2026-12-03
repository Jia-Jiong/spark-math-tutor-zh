"""Spark's released Transformers implementation for hosts without its vLLM plugin."""
import os
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class NativeSpark:
    def __init__(self, path, tokenizer, *, devices=1):
        self.sharded = devices > 1
        placement = {"": "cuda:0"}
        if self.sharded:
            if torch.cuda.device_count() != devices:
                raise ValueError("Shared classroom requires the four allocated training GPUs")
            config = AutoConfig.from_pretrained(path, trust_remote_code=True)
            placement = self.device_map(config, devices)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="eager", device_map=placement,
        ).eval()
        self.model.config.use_cache = True
        self.model.generation_config.use_cache = True

    @staticmethod
    def device_map(config, devices):
        # Spark uses F.linear(hidden, embedding.weight) for its tied output head.
        # Return the final hidden state to the embedding device before computing logits.
        layers = config.num_hidden_layers
        placement = {"model.embedding": 0, "model.norm": 0, "lm_head": 0}
        placement.update({f"model.layers.{i}": i * devices // layers for i in range(layers)})
        return placement

    def sleep(self):
        self.model.to("cpu")
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def generate(self, messages, params, seed=None):
        if not self.sharded:
            self.model.to("cuda:0")
        if seed is not None:
            torch.manual_seed(seed)
        tok = self.tokenizer
        options = dict(max_new_tokens=params["max_tokens"], pad_token_id=tok.pad_token_id,
                       do_sample=params["temperature"] > 0, use_cache=True)
        if options["do_sample"]:
            options.update(temperature=params["temperature"], top_p=params.get("top_p", 1.0),
                           top_k=max(0, params.get("top_k", 0)))
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in messages for _ in range(params.get("n", 1))]
        eos = self.model.generation_config.eos_token_id
        ends = set(eos if isinstance(eos, list) else [eos if eos is not None else tok.eos_token_id])
        results = []
        start, size = 0, int(os.getenv("SPARK_NATIVE_BATCH", "1" if self.sharded else "4"))
        while start < len(prompts):
            try:
                inputs = tok(prompts[start:start+size], padding=True, add_special_tokens=False, return_tensors="pt").to("cuda:0")
                output = self.model.generate(**inputs, **options)
                ids = output[:, inputs.input_ids.shape[1]:].tolist()
                del inputs, output
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                ids = None
            if ids is None:
                torch.cuda.empty_cache()
                continue
            for row in ids:
                stop = next((i for i, token in enumerate(row) if token in ends), None)
                results.append({"text": tok.decode(row[:stop], skip_special_tokens=True),
                                "finish": "length" if stop is None else "stop"})
            start += len(ids)
        n = params.get("n", 1)
        return [results[pos:pos+n] for pos in range(0, len(results), n)]
