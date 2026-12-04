"""Use owned loopback vLLM workers on allocated GPUs, or an HTTPS grading API."""

import json
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fullscreen.bank import digest

from .io import fingerprint


def checkpoint_id(path):
    weights = sorted(path.glob("*.safetensors")) or sorted(
        path.glob("pytorch_model*.bin")
    )
    if not weights or not (path / "config.json").is_file():
        raise ValueError(f"No complete Hugging Face checkpoint at {path}")
    files = sorted(set(weights + list(path.glob("*.json")) + list(path.glob("*.py"))))
    return fingerprint({p.name: digest(p) for p in files})


class TeacherReplicas:
    """One independent endpoint per teacher GPU; the item ID pins every turn."""
    def __init__(self, endpoints):
        if not endpoints:
            raise ValueError("No teacher endpoint available")
        self.endpoints = tuple(endpoints)

    def for_item(self, item_id):
        index = int(fingerprint(item_id), 16) % len(self.endpoints)
        return self.endpoints[index]


def teacher_for_item(actor, item_id):
    if isinstance(actor, TeacherReplicas):
        return actor.for_item(item_id)
    return actor


class Endpoint:
    def __init__(self, url, model, token=None):
        self.url, self.model, self.token = url.rstrip("/"), model, token

    def call(self, messages, **settings):
        body = dict(model=self.model, messages=messages, **settings)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        request = Request(
            self.url + "/chat/completions", json.dumps(body).encode(), headers
        )
        for attempt in range(5):
            try:
                with urlopen(request, timeout=600) as f:
                    response = json.load(f)
                break
            except (HTTPError, URLError, TimeoutError, ConnectionError) as error:
                if isinstance(error, HTTPError) and error.code not in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                if attempt == 4:
                    raise
                retry = (
                    error.headers.get("Retry-After", "")
                    if isinstance(error, HTTPError)
                    else ""
                )
                time.sleep(float(retry) if retry.isdigit() else 2**attempt)
        choices = sorted(response["choices"], key=lambda v: v["index"])
        if [c["index"] for c in choices] != list(range(settings.get("n", 1))):
            raise ValueError("Incomplete model response")
        outputs = []
        for c in choices:
            value = c["message"]["content"]
            if not isinstance(value, str) or c["finish_reason"] not in (
                "stop",
                "length",
            ):
                raise ValueError("Missing generation or unexpected stop reason")
            outputs.append({"text": value, "finish": c["finish_reason"]})
        return outputs, response["model"]


@contextmanager
def serve(python, path, tokenizer, gpu, name, log, *, student=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    args = [
        str(python),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(path),
        "--tokenizer",
        str(tokenizer),
        "--served-model-name",
        name,
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--enforce-eager",
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.92",
        "--generation-config",
        "vllm",
    ]
    if name in ("base", "spark_grpo_zero", "spark_tutorrl") and os.getenv("SPARK_NATIVE_TEACHER_PYTHON"):
        args = [os.environ["SPARK_NATIVE_TEACHER_PYTHON"], "-m", "tutor_eval.spark_service",
                "--model", str(path), "--tokenizer", str(tokenizer), "--port", str(port), "--name", name]
    if student:
        args.append("--language-model-only")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    env.pop("VLLM_USE_V1", None)
    token = env.get("VLLM_API_KEY")
    health = Request(
        url + "/models", headers={"Authorization": "Bearer " + token} if token else {}
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as logs:
        proc = subprocess.Popen(
            args, env=env, stdout=logs, stderr=logs, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"{name} exited with {proc.returncode}. See {log}"
                    )
                try:
                    with urlopen(health, timeout=2) as f:
                        if name in [item["id"] for item in json.load(f)["data"]]:
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"{name} startup timed out. See {log}")
            yield Endpoint(url, name, token)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
