"""Pinned model resolution and the two independent inference backends."""

import hashlib
import json

from .bank import HERE, digest

MODELS = {"student": "Qwen3.5-2B", "spark": "Spark-X2.6-4B"}
INSTRUCTIONS = {
    "en": r"Solve the following mathematics problem independently, showing your reasoning concisely. Put the final numeric answer in \boxed{}; write non-integers as reduced fractions.",
    "zh": r"请独立解题，简要写出推导，把最终数值放入 \boxed{}。整数直接写，非整数写最简分数。",
}


def model_spec(role):
    return json.loads((HERE / (MODELS[role] + ".json")).read_text())


def weights(role, root):
    spec = model_spec(role)
    path = root / MODELS[role]
    if any(not (path / item["rfilename"]).is_file() for item in spec["files"]):
        from huggingface_hub import snapshot_download

        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            local_dir=path,
            allow_patterns=[item["rfilename"] for item in spec["files"]],
        )
    for item in spec["files"]:
        file = path / item["rfilename"]
        if file.stat().st_size != item["size"]:
            raise ValueError(f"Incomplete model file: {file}")
        if item.get("lfs"):
            ok = digest(file) == item["lfs"]["sha256"]
        else:
            raw = file.read_bytes()
            ok = (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                == item["blobId"]
            )
        if not ok:
            raise ValueError(f"Model checksum mismatch: {file}")
    return path


def prompt(tok, row):
    return tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": INSTRUCTIONS[row["lang"]] + "\n" + row["problem"],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def seed(uid, trial):
    return int(
        hashlib.sha256(f"sourcepilot-v1:{uid}:{trial}".encode()).hexdigest()[:8], 16
    ) % (2**31 - 1)


def student(model, jobs, budget, concurrency, memory):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=budget + 2048,
        max_num_seqs=concurrency,
        gpu_memory_utilization=memory,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    tok = llm.get_tokenizer()
    engine = llm.llm_engine
    pending = {}
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < concurrency * 3:
            job = next(jobs, None)
            if job is None:
                exhausted = True
                break
            row, trial = job
            ids = tok.encode(prompt(tok, row), add_special_tokens=False)
            if len(ids) > 2048:
                raise ValueError(f"Question exceeds prompt budget: {row['id']}")
            req = f"{row['id']}/{trial}"
            params = SamplingParams(
                temperature=0.6,
                top_p=1,
                top_k=50,
                max_tokens=budget,
                seed=seed(row["id"], trial),
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            engine.add_request(req, {"prompt_token_ids": ids}, params)
            pending[req] = job
        if pending:
            for out in engine.step():
                if out.finished:
                    row, trial = pending.pop(out.request_id)
                    reply = out.outputs[0]
                    yield (
                        row,
                        trial,
                        reply.text,
                        reply.finish_reason,
                        len(reply.token_ids),
                    )


def teacher(model_path, jobs, budget, batch_size):
    from itertools import islice
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, padding_side="left", local_files_only=True
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    ends = set(eos if isinstance(eos, list) else [eos])
    while batch := list(islice(jobs, batch_size)):
        while batch:
            chunk = batch[:batch_size]
            batch_inputs = outputs = None
            try:
                texts = [prompt(tok, row) for row, _ in chunk]
                batch_inputs = tok(
                    texts, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to("cuda:0")
                with torch.inference_mode():
                    outputs = model.generate(
                        **batch_inputs,
                        do_sample=False,
                        max_new_tokens=budget,
                        pad_token_id=tok.pad_token_id,
                    )
                answers = outputs[:, batch_inputs.input_ids.shape[1] :].tolist()
            except torch.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
                answers = None
            finally:
                del outputs, batch_inputs
            if answers is None:
                batch_size = max(1, len(chunk) // 2)
                torch.cuda.empty_cache()
                continue
            for (row, trial), ids in zip(chunk, answers, strict=True):
                end = next((i + 1 for i, t in enumerate(ids) if t in ends), None)
                seq = ids[:end]
                yield (
                    row,
                    trial,
                    tok.decode(seq, skip_special_tokens=True),
                    "stop" if end else "length",
                    len(seq),
                )
            del batch[: len(chunk)]
