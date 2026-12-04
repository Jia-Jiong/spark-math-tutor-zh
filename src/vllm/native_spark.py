"""Spark's released Transformers implementation for hosts without its vLLM plugin."""
import gc
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, StopStringCriteria


class GeneratedTextStop:
    """Match released benchmark stops in each generated reply, excluding the padded prompt."""

    def __init__(self, criterion, prompt_width):
        self.criterion = criterion
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores, **kwargs):
        return self.criterion(input_ids[:, self.prompt_width:], scores)


def _available_host_bytes():
    # Slurm and systemd may impose a smaller cgroup limit than the host total.
    try:
        available = next(int(row.split()[1]) * 1024 for row in Path("/proc/meminfo").read_text().splitlines()
                         if row.startswith("MemAvailable:"))
        groups = [row.split(":", 2) for row in Path("/proc/self/cgroup").read_text().splitlines()]
        root = Path("/sys/fs/cgroup")
        legacy = next((group for _, controllers, group in groups if "memory" in controllers.split(",")), None)
        if legacy is not None:
            group, root = legacy, root / "memory"
            cap_file, usage_file = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            group = next(group for index, controllers, group in groups if index == "0" and not controllers)
            cap_file, usage_file = "memory.max", "memory.current"
        if ".." in Path(group).parts or not root.is_dir():
            return 0
        group_path = root / group.lstrip("/")
        if not group_path.is_dir():
            return 0
        for path in (group_path, *group_path.parents):
            if path == root.parent:
                break
            limit = path / cap_file
            if limit.is_file():
                cap = limit.read_text().strip()
                if cap != "max":
                    available = min(available, int(cap) - int((path / usage_file).read_text()))
    except (OSError, StopIteration, ValueError, IndexError):
        return 0
    return available


def _park_frozen_weights(module, mirror):
    if mirror is None:
        module.cpu()
        return {name: param.detach() for name, param in module.named_parameters()}

    # Use Module's own device-move semantics, including Parameters and any dynamic
    # buffers. Only the immutable Parameters can be restored from the host copy.
    weights = {id(param): mirror[name] for name, param in module.named_parameters()}

    def to_host(tensor):
        saved = weights.get(id(tensor))
        return tensor.cpu() if saved is None else saved

    module._apply(to_host)
    return mirror


class NativeSpark:
    def __init__(self, path, tokenizer, *, devices=1):
        self.sharded = devices > 1
        self.sleeping = False
        self.placement = {"": "cuda:0"}
        if self.sharded:
            if torch.cuda.device_count() != devices:
                raise ValueError("Spark shard count must match this replica's visible GPUs")
            config = AutoConfig.from_pretrained(path, trust_remote_code=True)
            self.placement = self.device_map(config, devices)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="eager", device_map=self.placement,
        ).eval()
        if self.sharded:
            if __package__:
                from .spark_prefill import enable_bounded_prefill
            else:  # The isolated rollout subprocess imports native_spark as a standalone module.
                from spark_prefill import enable_bounded_prefill
            enable_bounded_prefill(self.model)
        self.tied_head = self.model.get_input_embeddings().weight is self.model.lm_head.weight
        self.host_weights = None
        if self.sharded and os.getenv("SPARK_NATIVE_HOST_MIRROR", "1") == "1":
            size = sum(p.numel() * p.element_size() for p in self.model.parameters())
            replicas = int(os.getenv("SPARK_NATIVE_REPLICAS", "1"))
            # Leave room for both the replicas and other workers sharing this host.
            if _available_host_bytes() >= 2 * size * replicas:
                self.host_weights = {}
            print(f"Spark frozen host weights: mirror={self.host_weights is not None} "
                  f"bytes_per_replica={size}", file=sys.stderr, flush=True)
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

    def move_weights(self, *, to_cpu):
        if not self.sharded:
            self.model.to("cpu" if to_cpu else "cuda:0")
            return
        started = time.monotonic()
        reuse = to_cpu and bool(self.host_weights)
        # These are resident CUDA modules, with Accelerate input-device hooks. Park the
        # individual modules and restore their original devices before the next forward.
        for name, gpu in self.placement.items():
            if name == "lm_head" and self.tied_head:
                continue
            module = self.model.get_submodule(name)
            if to_cpu and self.host_weights is not None:
                self.host_weights[name] = _park_frozen_weights(module, self.host_weights.get(name))
            else:
                module.to("cpu" if to_cpu else f"cuda:{gpu}")
            if name == "model.embedding" and self.tied_head:
                self.model.lm_head.weight = self.model.get_input_embeddings().weight
        print(f"Spark teacher GPUs {os.getenv('CUDA_VISIBLE_DEVICES')} "
              f"weight_move={'park' if to_cpu else 'wake'} reused_host={reuse} "
              f"seconds={time.monotonic() - started:.3f}", file=sys.stderr, flush=True)

    def sleep(self):
        if not self.sleeping:
            self.move_weights(to_cpu=True)
            torch.cuda.empty_cache()
            self.sleeping = True

    def decode_batch(self, encoded, options, stop_criterion=None):
        tok = self.tokenizer
        inputs = tok.pad({"input_ids": encoded}, padding=True, return_tensors="pt").to("cuda:0")
        if stop_criterion is not None:
            options = dict(options, stopping_criteria=[GeneratedTextStop(stop_criterion, inputs.input_ids.shape[1])])
        output = self.model.generate(**inputs, **options)
        return output[:, inputs.input_ids.shape[1]:].tolist()

    @torch.inference_mode()
    def generate(self, messages, params, seed=None):
        started = time.monotonic()
        if self.sleeping:
            self.move_weights(to_cpu=False)
            self.sleeping = False
        if seed is not None:
            torch.manual_seed(seed)
        tok = self.tokenizer
        options = dict(max_new_tokens=params["max_tokens"], pad_token_id=tok.pad_token_id,
                       do_sample=params["temperature"] > 0, use_cache=True)
        if options["do_sample"]:
            options.update(temperature=params["temperature"], top_p=params.get("top_p", 1.0),
                           top_k=max(0, params.get("top_k", 0)))
        n = params.get("n", 1)
        stops = params.get("stop") or ()
        stops = (stops,) if isinstance(stops, str) else tuple(s for s in stops if s)
        criterion = None
        if stops:
            if stops != getattr(self, "_stop_strings", None):
                self._stop_criterion = StopStringCriteria(tok, stops)
                self._stop_strings = stops
            criterion = self._stop_criterion
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in messages]
        encoded = tok(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        # Decode similar-length prompts together to reduce left-padding, then restore input order.
        order = sorted(range(len(messages) * n), key=lambda i: len(encoded[i // n]))
        eos = self.model.generation_config.eos_token_id
        ends = set(eos if isinstance(eos, list) else [eos if eos is not None else tok.eos_token_id])
        results = [None] * len(order)
        size = int(os.getenv("SPARK_NATIVE_BATCH", "1" if self.sharded else "4"))
        if size < 1:
            raise ValueError("SPARK_NATIVE_BATCH must be positive")
        start, tokens, batches, smallest, largest = 0, 0, 0, size, 0
        while start < len(order):
            group = order[start:start+size]
            try:
                ids = self.decode_batch([encoded[i // n] for i in group], options, criterion)
            except torch.OutOfMemoryError:
                if len(group) == 1:
                    raise
                size = max(1, len(group) // 2)
                print(f"Spark teacher GPUs {os.getenv('CUDA_VISIBLE_DEVICES')} reducing microbatch "
                      f"from {len(group)} to {size} at prompt length {len(encoded[group[-1] // n])}", file=sys.stderr)
                ids = None
            if ids is None:
                gc.collect()
                torch.cuda.empty_cache()
                continue
            for i, row in zip(group, ids, strict=True):
                stop = next((pos for pos, token in enumerate(row) if token in ends), None)
                tokens += len(row) if stop is None else stop + 1
                results[i] = {"text": tok.decode(row[:stop], skip_special_tokens=True),
                              "finish": "length" if stop is None else "stop"}
            start += len(ids)
            batches += 1
            smallest, largest = min(smallest, len(ids)), max(largest, len(ids))
        if self.sharded:
            elapsed = time.monotonic() - started
            print(f"Spark teacher GPUs {os.getenv('CUDA_VISIBLE_DEVICES')} trajectories={len(results)} "
                  f"generated_tokens={tokens} seconds={elapsed:.2f} tokens/s={tokens/elapsed:.2f} "
                  f"microbatches={batches} min_batch={smallest} max_batch={largest}", file=sys.stderr)
        return [results[pos:pos+n] for pos in range(0, len(results), n)]
