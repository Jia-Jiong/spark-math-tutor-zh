"""Run the Spark-compatible vLLM in its own environment, outside TutorRL's vLLM 0.8.3."""

import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


class IsolatedEngine:
    def __init__(self, python, config, policy_dir=None, *, disable_thinking=False):
        self.native = bool(policy_dir and os.getenv("SPARK_NATIVE_TEACHER_PYTHON"))
        self.shards = int(os.getenv("SPARK_CLASSROOM_SHARDS", "1")) if self.native else 1
        self.python = os.getenv("SPARK_NATIVE_TEACHER_PYTHON") if self.native else python
        self.base = config.model_name_or_path
        self.policy_dir = Path(policy_dir) if policy_dir else None
        self.disable_thinking = bool(policy_dir) or disable_thinking
        cfg = config.vllm
        self.settings = dict(
            tensor_parallel_size=cfg.number_of_gpus_per_instance,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_model_len=cfg.max_length,
            max_num_seqs=cfg.max_num_seqs,
            enforce_eager=cfg.enforce_eager,
            enable_prefix_caching=False,
            enable_sleep_mode=True,
            trust_remote_code=True,
        )
        if disable_thinking and not policy_dir and "qwen3.5" in self.base.lower():
            self.settings["language_model_only"] = True
        if os.environ.get("SPARK_FORMAL_RESUME"):
            self.settings.update(enforce_eager=True, max_num_seqs=32, distributed_executor_backend="mp")
        self.sleep_after_batch = cfg.load_and_unload
        self.process = None
        self.current = None
        atexit.register(self.close)

    def close(self):
        if self.process:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            self.process = None

    def request(self, data):
        self.process.stdin.write(json.dumps(data, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                "Rollout worker exited; see its stderr for the engine failure"
            )
        return json.loads(line)

    def sleep(self):
        if self.shards > 1:
            self.close()
        elif self.process:
            self.request(dict(op="sleep"))

    def run_batch(self, messages, sampling_params, meta=None):
        if not messages:
            return []
        if meta:
            raise ValueError(
                "Use disk policy snapshots with the isolated rollout worker"
            )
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
        if self.current != path or self.process is None:
            self.close()
            self.process = subprocess.Popen(
                [self.python, "-u", __file__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            self.request(
                dict(
                    op="load", native=self.native, shards=self.shards,
                    model=path,
                    tokenizer=self.base,
                    kwargs=self.settings,
                    disable_thinking=self.disable_thinking,
                )
            )
            self.current = path
        params = {
            k: getattr(sampling_params, k)
            for k in ("n", "temperature", "top_k", "top_p", "max_tokens")
        }
        texts = self.request(
            dict(
                op="generate",
                messages=messages,
                params=params,
                sleep_after=self.sleep_after_batch and self.shards == 1,
            )
        )
        if self.shards > 1 and self.sleep_after_batch:
            # Release all four CUDA contexts before the colocated student or judge wakes.
            self.close()
        if len(texts) != len(messages) or any(
            len(group) != params["n"] for group in texts
        ):
            raise RuntimeError("Incomplete classroom rollout")
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=t) for t in group])
            for group in texts
        ]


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
                print("true", file=replies, flush=True)
                continue
            from vllm import LLM, SamplingParams
            llm = LLM(model=req["model"], tokenizer=req["tokenizer"], **req["kwargs"])
            tokenizer = llm.get_tokenizer()
            template_args = {"enable_thinking": False} if req["disable_thinking"] else {}
        elif req["op"] == "generate":
            if native:
                groups = engine.generate(req["messages"], req["params"])
                if req["sleep_after"]:
                    engine.sleep()
                print(json.dumps([[o["text"] for o in g] for g in groups], ensure_ascii=False), file=replies, flush=True)
                continue
            if sleeping:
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
            outputs = llm.generate(
                prompts, SamplingParams(**req["params"]), use_tqdm=False
            )
            result = [[c.text for c in output.outputs] for output in outputs]
            if req["sleep_after"]:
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
