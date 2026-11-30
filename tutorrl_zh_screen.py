"""Independent vLLM students for offline screening, with a single result writer."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import hashlib
from itertools import chain, islice
import multiprocessing
import os

from src.utils.answers import extract_answer


def visible_devices(replicas):
    if replicas < 1:
        raise ValueError("replicas must be positive")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return [str(i) for i in range(replicas)]
    devices = [v.strip() for v in mask.split(",") if v.strip()]
    if "-1" in devices or len(devices) < replicas or len(set(devices)) != len(devices):
        raise ValueError("CUDA_VISIBLE_DEVICES does not expose enough distinct GPUs")
    return devices[:replicas]


def row_seed(row_id):
    return int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16) % (2**31 - 1)


class Student:
    def __init__(self, model, revision, tp, prompt):
        from vllm import LLM, SamplingParams

        self.engine = LLM(
            model=model,
            revision=revision,
            tokenizer_revision=revision,
            tensor_parallel_size=tp,
            max_model_len=12000,
            max_num_seqs=64,
            seed=42,
            trust_remote_code=True,
        )
        self.tokenizer = self.engine.get_tokenizer()
        self.params = SamplingParams
        self.prompt = prompt

    def generate(self, batch):
        prompts, params = [], []
        for row_id, problem in batch:
            content = self.prompt.replace("{{ problem }}", problem)
            ids = self.tokenizer.apply_chat_template(
                [dict(role="user", content=content)],
                add_generation_prompt=True,
                tokenize=True,
            )
            prompts.append(dict(prompt_token_ids=ids))
            seed = row_seed(row_id)
            params.append(
                self.params(
                    n=64,
                    temperature=0.6,
                    top_k=50,
                    top_p=1.0,
                    max_tokens=3900,
                    seed=seed,
                )
            )
        outputs = self.engine.generate(prompts, params, use_tqdm=False)
        if len(outputs) != len(batch):
            raise RuntimeError("Incomplete difficulty screening batch")
        results = []
        for (row_id, _), result in zip(batch, outputs):
            if len(result.outputs) != 64:
                raise RuntimeError(f"Expected 64 student answers for {row_id}")
            answers = [extract_answer(x.text) for x in result.outputs]
            tokens = sum(len(x.token_ids) for x in result.outputs)
            results.append((row_id, answers, tokens))
        return results


_student = None


def init_worker(device, model, revision, prompt):
    global _student
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    _student = Student(model, revision, 1, prompt)


def generate_worker(batch):
    return _student.generate(batch)


def pending_batches(scope, scores, batch_size, target):
    """Stop only after the contiguous registered prefix contains enough eligible items."""
    remaining = (r for r in scope if r["id"] not in scores)
    prefix = qualified = 0
    while True:
        if target:
            while prefix < len(scope) and scope[prefix]["id"] in scores:
                qualified += int(1 <= scores[scope[prefix]["id"]] <= 38)
                prefix += 1
                if qualified >= target:
                    return
        batch = [(r["id"], r["problem"]) for r in islice(remaining, batch_size)]
        if not batch:
            return
        yield batch


def generate_batches(batches, model, revision, tp, replicas, prompt):
    first = next(batches, None)
    if first is None:
        return
    work = chain((first,), batches)
    if replicas == 1:
        student = Student(model, revision, tp, prompt)
        for batch in work:
            yield student.generate(batch)
        return

    ctx = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        pending = {}
        for device in visible_devices(replicas):
            batch = next(work, None)
            if batch is None:
                break
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    initializer=init_worker,
                    initargs=(device, model, revision, prompt),
                )
            )
            pending[pool.submit(generate_worker, batch)] = pool
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for finished in done:
                pool = pending.pop(finished)
                yield finished.result()
                batch = next(work, None)
                if batch is not None:
                    pending[pool.submit(generate_worker, batch)] = pool


def project_remaining(candidates, scores, strata, tokens_per_second, target):
    """Walk the actual screening queue, using pilot estimates only for unknown scores."""
    expected_hits = estimated_tokens = remaining = 0
    lengths_known = True
    for r in candidates:
        if r["id"] in scores:
            expected_hits += int(1 <= scores[r["id"]] <= 38)
        else:
            cell = strata[(r["source"], r["stage"])]
            expected_hits += cell["eligible"] / cell["screened"]
            remaining += 1
            if cell["timed_questions"]:
                estimated_tokens += cell["output_tokens"] / cell["timed_questions"]
            else:
                lengths_known = False
        if expected_hits >= target - 1e-7:
            break
    return dict(
        target_reachable_at_pilot_rates=expected_hits >= target - 1e-7,
        remaining_questions_estimate=remaining,
        remaining_hours_estimate=(
            round(estimated_tokens / tokens_per_second / 3600, 2)
            if tokens_per_second and lengths_known
            else None
        ),
    )
