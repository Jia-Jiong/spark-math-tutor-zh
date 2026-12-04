"""Rolling per-GPU screening with exact rejection once 39 answers are correct."""

import asyncio
import csv
from datetime import datetime
import inspect
import multiprocessing
import os
from queue import Empty
import traceback

from src.utils.answers import literal_match, extract_answer
from tutorrl_zh_screen import row_seed, visible_devices


async def screen_question(row, engine, tokenizer, template):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    row_id, problem, gold = row
    content = template.replace("{{ problem }}", problem)
    ids = tokenizer.apply_chat_template(
        [dict(role="user", content=content)], add_generation_prompt=True, tokenize=True
    )
    answers, tokens = [], 0
    for offset, count in ((0, 48), (48, 16)):
        params = SamplingParams(
            n=count,
            temperature=0.6,
            top_k=50,
            top_p=1.0,
            max_tokens=3900,
            seed=row_seed(row_id) + offset,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        final = None
        async for output in engine.generate(
            dict(prompt_token_ids=ids), params, f"{row_id}/{offset}"
        ):
            final = output
        if final is None or not final.finished or len(final.outputs) != count:
            raise RuntimeError(f"Incomplete student answers for {row_id}/{offset}")
        for sample in final.outputs:
            answers.append(extract_answer(sample.text))
            tokens += len(sample.token_ids)
        if offset == 0 and sum(literal_match(a, gold) for a in answers) >= 39:
            break
    return row_id, answers, tokens


async def run_device(
    rank, jobs, returns, model, revision, template, slots, memory, seqs
):
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=model,
            revision=revision,
            tokenizer_revision=revision,
            tensor_parallel_size=1,
            max_model_len=12000,
            max_num_seqs=seqs,
            gpu_memory_utilization=memory,
            enable_prefix_caching=True,
            seed=42,
            trust_remote_code=True,
        )
    )
    try:
        tokenizer = engine.get_tokenizer()
        if inspect.isawaitable(tokenizer):
            tokenizer = await tokenizer

        async def consume():
            while True:
                row = await asyncio.to_thread(jobs.get)
                if row is None:
                    return
                result = await screen_question(row, engine, tokenizer, template)
                returns.put((rank, result, None))

        consumers = [asyncio.create_task(consume()) for _ in range(slots)]
        try:
            await asyncio.gather(*consumers)
        except BaseException:
            returns.put((rank, None, traceback.format_exc()))
            for task in consumers:
                task.cancel()
            raise
    finally:
        engine.shutdown()


def worker(device, rank, *args):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    asyncio.run(run_device(rank, *args))


def fast_results(
    batches, lookup, model, revision, replicas, template, slots, memory, seqs
):
    ctx = multiprocessing.get_context("spawn")
    tasks = (
        (row_id, question, lookup[row_id]["answer"])
        for batch in batches
        for row_id, question in batch
    )
    devices = visible_devices(replicas)
    queues, workers = [], []
    returns = ctx.Queue()
    outstanding = 0

    def assign(rank):
        nonlocal outstanding
        row = next(tasks, None)
        if row is not None:
            queues[rank].put(row)
            outstanding += 1
            return True
        return False

    try:
        # Give each GPU a question before allocating additional slots.
        for rank, device in enumerate(devices):
            jobs = ctx.Queue()
            queues.append(jobs)
            if not assign(rank):
                break
            proc = ctx.Process(
                target=worker,
                args=(
                    device,
                    rank,
                    jobs,
                    returns,
                    model,
                    revision,
                    template,
                    slots,
                    memory,
                    seqs,
                ),
            )
            proc.start()
            workers.append(proc)
        for _ in range(slots - 1):
            for rank in range(len(workers)):
                assign(rank)
        while outstanding:
            for proc in workers:
                if proc.exitcode is not None:
                    raise RuntimeError(
                        f"Student worker {proc.pid} stopped with status {proc.exitcode}"
                    )
            try:
                rank, result, error = returns.get(timeout=2)
            except Empty:
                continue
            if error:
                raise RuntimeError(
                    f"Student worker on GPU {devices[rank]} failed:\n{error}"
                )
            outstanding -= 1
            yield [result]
            assign(rank)
    finally:
        for jobs in queues:
            for _ in range(slots):
                jobs.put(None)
        for proc in workers:
            proc.join(timeout=10 if outstanding else 60)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
        for channel in [returns, *queues]:
            channel.cancel_join_thread()
            channel.close()


def gpu_summary(path, first_result, last_result):
    """Per-card utilization between the first and the last completed question."""
    cards = {}
    with path.open() as log:
        for row in csv.reader(log, skipinitialspace=True):
            try:
                stamp, index, uuid, utilization, used, total = row
                ts = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
                utilization, used, total = int(utilization), int(used), int(total)
            except ValueError:
                continue
            if first_result <= ts <= last_result:
                card = cards.setdefault(
                    uuid,
                    dict(
                        index=index,
                        samples=0,
                        utilization_sum=0,
                        peak_used_mib=0,
                        total_mib=total,
                    ),
                )
                card["samples"] += 1
                card["utilization_sum"] += utilization
                card["peak_used_mib"] = max(card["peak_used_mib"], used)
    for card in cards.values():
        card["mean_gpu_util_percent"] = round(
            card.pop("utilization_sum") / card["samples"], 1
        )
    return cards


def monitored_results(results, out, telemetry):
    """Record the driver's per-card samples for this invocation if nvidia-smi is available."""
    import shutil
    import subprocess
    import time
    from contextlib import ExitStack

    with ExitStack() as stack:
        tool = shutil.which("nvidia-smi")
        proc = None
        if tool:
            path = out / f"gpu-{time.time_ns()}.csv"
            log = stack.enter_context(path.open("w"))
            try:
                proc = subprocess.Popen(
                    [
                        tool,
                        "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total",
                        "--format=csv,nounits",
                        "-l",
                        "2",
                    ],
                    stdout=log,
                    stderr=subprocess.DEVNULL,
                )
                telemetry["gpu_csv"] = path.name
            except OSError as exc:
                telemetry["monitor_error"] = str(exc)
        first_result = last_result = None
        try:
            for result in results:
                last_result = time.time()
                if first_result is None:
                    first_result = last_result
                yield result
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                elif proc.returncode:
                    telemetry["monitor_error"] = (
                        f"nvidia-smi exited with {proc.returncode}"
                    )
                if first_result is not None:
                    telemetry["cards"] = gpu_summary(path, first_result, last_result)
