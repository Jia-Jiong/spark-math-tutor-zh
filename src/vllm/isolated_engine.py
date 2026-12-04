"""Run the Spark-compatible vLLM in its own environment, outside TutorRL's vLLM 0.8.3."""

import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


def await_judge_weights(status_path, model_path):
    """Wait only at the first actual ballot, also before consuming cached ballots."""
    from src.vllm.rollout_cache import pinned_judge_release

    expected = pinned_judge_release()
    deadline = time.monotonic() + 8 * 3600  # Below the trainer's ten-hour distributed barrier.
    announced = False
    while True:
        # The launcher publishes the initial status before spawning the classroom.
        status = json.loads(Path(status_path).read_text())
        if (status["repo"] != expected["repo"] or status["revision"] != expected["revision"]
                or Path(status["local_path"]).resolve() != Path(model_path).resolve()):
            raise RuntimeError("Judge preparation status belongs to a different release or directory")
        if status["state"] == "ready":
            fingerprint = status["fingerprint"]
            if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(
                    char not in "0123456789abcdef" for char in fingerprint):
                raise RuntimeError("Missing verified judge model fingerprint")
            return fingerprint
        if status["state"] == "failed":
            raise RuntimeError(f"Judge preparation failed: {status.get('error', 'see preparation log')}")
        if status["state"] != "preparing":
            raise RuntimeError(f"Unrecognized judge preparation state: {status['state']!r}")
        if not announced:
            print("Classroom finished; waiting for the verified local training judge", flush=True)
            announced = True
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Training judge still preparing after eight hours: {status_path}")
        try:
            os.kill(status["prep_pid"], 0)
        except ProcessLookupError as error:
            # Re-read the atomically published status in case the worker just finished.
            if json.loads(Path(status_path).read_text())["state"] != "preparing":
                continue
            raise RuntimeError("Training judge preparation worker exited without a result") from error
        time.sleep(2)


class IsolatedEngine:
    def __init__(self, python, config, policy_dir=None, *, disable_thinking=False, training_judge=False, student=False):
        self.training_judge = training_judge
        self.verified_judge = None
        self.native = bool(policy_dir and os.getenv("SPARK_NATIVE_TEACHER_PYTHON"))
        self.shards = int(os.getenv("SPARK_CLASSROOM_SHARDS", "1")) if self.native else 1
        self.replicas = int(os.getenv("SPARK_NATIVE_REPLICAS", "1")) if self.native else 1
        self.devices = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
        if student:
            self.replicas = int(os.environ.get("SPARK_STUDENT_REPLICAS", "1"))
            if self.replicas > 1:
                if len(self.devices) != 4 or self.replicas not in (2, 4):
                    raise ValueError("Student replicas must divide the four allocated devices")
                self.shards = len(self.devices) // self.replicas
        if self.replicas > 1 and (len(self.devices) != self.replicas * self.shards or
                                  len(set(self.devices)) != len(self.devices)):
            raise ValueError("Rollout replicas require disjoint allocated GPU groups")
        if self.replicas < 1 or self.shards < 1:
            raise ValueError("Rollout replicas and shards must be positive")
        self.python = os.getenv("SPARK_NATIVE_TEACHER_PYTHON") if self.native else python
        self.base = config.model_name_or_path
        self.policy_dir = Path(policy_dir) if policy_dir else None
        self.disable_thinking = bool(policy_dir) or disable_thinking
        cfg = config.vllm
        self.settings = dict(
            tensor_parallel_size=self.shards if student and self.replicas > 1 else cfg.number_of_gpus_per_instance,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_model_len=cfg.max_length,
            max_num_seqs=cfg.max_num_seqs,
            enforce_eager=cfg.enforce_eager,
            enable_prefix_caching=False,
            enable_sleep_mode=True,
            trust_remote_code=True,
        )
        if training_judge or (disable_thinking and not policy_dir and "qwen3.5" in self.base.lower()):
            self.settings["language_model_only"] = True
        if os.environ.get("SPARK_FORMAL_RESUME"):
            self.settings.update(enforce_eager=True, max_num_seqs=32, distributed_executor_backend="mp")
        self.sleep_after_batch = cfg.load_and_unload
        self.processes = []
        self.current = None
        atexit.register(self.close)

    def close(self):
        for proc in self.processes:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        for proc in self.processes:
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        self.processes = []
        self.current = None

    @contextmanager
    def final_generation(self):
        """Keep this actor awake through its last requests, then release all of its devices."""
        # Classroom inference owns this engine exclusively until it hands the GPUs to the next actor.
        previous = self.sleep_after_batch
        self.sleep_after_batch = False
        try:
            yield
        finally:
            self.sleep_after_batch = previous
            self.close()

    @staticmethod
    def request(proc, data):
        proc.stdin.write(json.dumps(data, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Rollout worker exited; see its stderr for the engine failure")
        return json.loads(line)

    def load(self, path):
        self.close()
        for rank in range(self.replicas):
            env = os.environ.copy()
            if self.native:
                options = [v for v in env.get("PYTORCH_CUDA_ALLOC_CONF", "").split(",")
                           if v and not v.startswith("expandable_segments:")]
                env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(options + ["expandable_segments:True"])
            if self.replicas > 1:
                group = self.devices[rank * self.shards:(rank + 1) * self.shards]
                env["CUDA_VISIBLE_DEVICES"] = ",".join(group)
                env["SPARK_ROLLOUT_SUBGROUP"] = "1"
            self.processes.append(subprocess.Popen(
                [self.python, "-u", __file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", env=env,
            ))
        requests = [dict(op="load", native=self.native, shards=self.shards,
                         replica=rank, model=path, tokenizer=self.base, training_judge=self.training_judge,
                         kwargs=self.settings, disable_thinking=self.disable_thinking)
                    for rank in range(self.replicas)]
        self.call_all(requests)
        self.current = path

    def call_all(self, requests):
        if len(self.processes) == 1:
            return [self.request(self.processes[0], requests[0])]
        with ThreadPoolExecutor(max_workers=self.replicas) as pool:
            return list(pool.map(self.request, self.processes, requests))

    def sleep(self):
        if self.processes:
            self.call_all([dict(op="sleep") for _ in self.processes])

    def model_path(self):
        path = self.base
        if self.policy_dir:
            checkpoints = [
                (int(p.name[11:]), p)
                for p in self.policy_dir.glob("checkpoint-*")
                if p.name[11:].isdigit() and (p / "config.json").is_file()
            ]
            if not checkpoints:
                raise RuntimeError(
                    "No published teacher policy snapshot in " + str(self.policy_dir)
                )
            path = str(max(checkpoints)[1].resolve())
        return path

    def run_batch(self, messages, sampling_params, meta=None):
        if not messages:
            return []
        if meta:
            raise ValueError(
                "Use disk policy snapshots with the isolated rollout worker"
            )
        path = self.model_path()
        from src.vllm import rollout_cache
        params = {k: getattr(sampling_params, k)
                  for k in ("n", "temperature", "top_k", "top_p", "max_tokens")}
        if self.training_judge and self.verified_judge is None and os.getenv("SPARK_JUDGE_PREP_STATUS"):
            self.verified_judge = await_judge_weights(os.environ["SPARK_JUDGE_PREP_STATUS"], path)
        cache_path = rollout_cache.call_path(self, messages, params, verified_judge=self.verified_judge)
        texts = rollout_cache.read(cache_path, len(messages), params["n"]) if cache_path else None
        if texts is None:
            if self.current != path or not self.processes:
                self.load(path)
            texts = self.generate_groups(messages, params, cache_path)
            if cache_path:
                rollout_cache.write(cache_path, texts)
        elif cache_path:
            print(f"Replayed classroom call {cache_path.name} ({len(texts)} trajectories)", flush=True)
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=t) for t in group])
            for group in texts
        ]

    def generate_groups(self, messages, params, cache_path):
        indices = list(range(len(messages)))
        if self.replicas > 1:
            # Round-robin long and short histories across replicas before local token bucketing.
            indices.sort(key=lambda i: sum(len(m["content"]) for m in messages[i]), reverse=True)
        chunks = [indices[rank::self.replicas] for rank in range(self.replicas)]
        requests = [dict(op="generate", messages=[messages[i] for i in chunk],
                         params=params, sleep_after=self.sleep_after_batch) for chunk in chunks]
        if cache_path:
            # The previous draws may be restored without waking a worker. Reseed every
            # new logical call; repeated prompts within a GRPO group get distinct draws.
            from src.vllm.rollout_cache import digest
            for rank, (request, chunk) in enumerate(zip(requests, chunks)):
                request["seed"] = int(digest([cache_path.name, "replica", rank])[:15], 16)
                request["prompt_seeds"] = [int(digest([cache_path.name, i])[:15], 16) for i in chunk]
        responses = self.call_all(requests)
        texts = [None] * len(messages)
        for chunk, replica_texts in zip(chunks, responses, strict=True):
            for i, group in zip(chunk, replica_texts, strict=True):
                texts[i] = group
        if len(texts) != len(messages) or any(
            len(group) != params["n"] for group in texts
        ):
            raise RuntimeError("Incomplete classroom rollout")
        return texts


def shared_vllm_settings(model, settings, *, training_judge=False):
    """Budget each TP rank using its physical GPU's currently unclaimed memory."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if training_judge and (len(set(devices)) != 4 or len(devices) != 4 or settings["tensor_parallel_size"] != 4):
        raise RuntimeError("Qwen3.8-27B training judge requires one TP=4 group on the four allocated devices")
    if (not training_judge and not os.getenv("SPARK_ROLLOUT_SUBGROUP")
            and (os.environ.get("SPARK_NATIVE_REPLICAS") != "2" or len(devices) != 4)):
        return settings
    stats = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(devices), "--query-gpu=index,memory.free,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    memory = {}
    for line in stats.splitlines():
        index, free, total = (field.strip() for field in line.split(","))
        memory[index] = int(free), int(total)
    if set(memory) != set(devices):
        raise RuntimeError(f"vLLM memory inventory {sorted(memory)} differs from allocated GPUs {devices}")

    guard_mib = 1536
    cap = min(settings["gpu_memory_utilization"],
              min((free - guard_mib) / total for free, total in memory.values()))
    # vLLM fractions are relative to TOTAL memory. Round down, including its smaller
    # per-rank CUDA initialization overhead in the reserved headroom.
    cap = int(cap * 10000) / 10000
    if cap <= 0:
        raise RuntimeError(f"Cannot start {model} with {guard_mib} MiB headroom; available GPU memory: {memory}")
    if training_judge:
        # The safetensors index includes the unused vision tower, making this a
        # conservative estimate. vLLM measures actual KV capacity after loading.
        index = json.loads((Path(model) / "model.safetensors.index.json").read_text())
        weight_bytes = sum((Path(model) / name).stat().st_size for name in set(index["weight_map"].values()))
        weight_mib = weight_bytes / (4 * 1024 ** 2)
        budget_mib = min(cap * total for _, total in memory.values())
        if budget_mib <= weight_mib:
            raise RuntimeError(f"Insufficient per-rank budget for judge {model}: {budget_mib:.0f} MiB "
                               f"available after headroom, {weight_mib:.0f} MiB/rank estimated weights. "
                               "Free memory on the four allocated devices before retrying.")
    settings = dict(settings, gpu_memory_utilization=cap, enable_chunked_prefill=True,
                    max_num_batched_tokens=2048, max_num_seqs=min(settings["max_num_seqs"], 32))
    free_mib = {gpu: mem[0] for gpu, mem in memory.items()}
    budgets = {gpu: int(cap * mem[1]) for gpu, mem in memory.items()}
    print(f"Shared vLLM {Path(model).name}: free_MiB={free_mib} budgets_MiB={budgets} "
          f"utilization={cap} reserve_MiB={guard_mib} batched_tokens=2048 "
          f"max_num_seqs={settings['max_num_seqs']}", file=sys.stderr, flush=True)
    return settings


def worker():
    # CUDA workers and libraries are free to print logs. Reserve a separate fd for the JSON replies.
    replies = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.pop("VLLM_USE_V1", None)

    sleeping = False
    for line in sys.stdin:
        req = json.loads(line)
        result = True
        if req["op"] == "load":
            native = req.get("native", False)
            if native:
                from native_spark import NativeSpark
                engine = NativeSpark(req["model"], req["tokenizer"], devices=req.get("shards", 1))
                import hashlib
                import torch
                run_tag = f"{Path(req['model']).name}:{req.get('replica', 0)}"
                seed = int.from_bytes(hashlib.sha256(("spark-classroom:" + run_tag).encode()).digest()[:8], "big")
                torch.manual_seed(seed)
                print(f"Spark teacher replica {req.get('replica', 0)} on GPUs "
                      f"{os.getenv('CUDA_VISIBLE_DEVICES')} ready, policy {Path(req['model']).name}", file=sys.stderr)
                print("true", file=replies, flush=True)
                continue
            from vllm import LLM, SamplingParams
            settings = shared_vllm_settings(req["model"], req["kwargs"], training_judge=req.get("training_judge", False))
            llm = LLM(model=req["model"], tokenizer=req["tokenizer"], **settings)
            tokenizer = llm.get_tokenizer()
            template_args = {"enable_thinking": False} if req["disable_thinking"] else {}
        elif req["op"] == "generate":
            if native:
                groups = engine.generate(req["messages"], req["params"], seed=req.get("seed")) if req["messages"] else []
                if req["sleep_after"]:
                    engine.sleep()
                print(json.dumps([[o["text"] for o in g] for g in groups], ensure_ascii=False), file=replies, flush=True)
                continue
            if sleeping and req["messages"]:
                llm.wake_up()
                sleeping = False
            prompts = [
                {
                    "prompt_token_ids": tokenizer.apply_chat_template(
                        m, tokenize=True, return_dict=False, add_generation_prompt=True, **template_args
                    )
                }
                for m in req["messages"]
            ]
            if "prompt_seeds" in req:
                params = [SamplingParams(**req["params"], seed=seed) for seed in req["prompt_seeds"]]
            else:
                params = SamplingParams(**req["params"])
            outputs = llm.generate(prompts, params, use_tqdm=False) if prompts else []
            result = [[c.text for c in output.outputs] for output in outputs]
            if req["sleep_after"] and not sleeping:
                llm.sleep(level=1)
                sleeping = True
        elif req["op"] == "sleep":
            if native:
                engine.sleep()
            elif not sleeping:
                llm.sleep(level=1)
                sleeping = True
        else:
            raise ValueError(req["op"])
        print(json.dumps(result, ensure_ascii=False), file=replies, flush=True)


if __name__ == "__main__":
    worker()
