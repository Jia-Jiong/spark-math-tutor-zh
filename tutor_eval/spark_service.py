"""Local Spark teacher endpoint using the same released model code as training rollouts."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
import uvicorn
from src.vllm.native_spark import NativeSpark


def app_for(path, tokenizer, name):
    queue = asyncio.Queue()

    async def process():
        engine = await asyncio.to_thread(NativeSpark, path, tokenizer)
        while True:
            req, result = await queue.get()
            batch = [(req, result)]
            # Only greedy generations can share a batch without changing individual seeds.
            if req["temperature"] == 0:
                await asyncio.sleep(0.015)
                for _ in range(min(queue.qsize(), 7)):
                    other, pending = queue.get_nowait()
                    if all(other.get(k) == req.get(k) for k in ("temperature", "max_tokens", "n", "top_k", "top_p", "stop")):
                        batch.append((other, pending))
                    else:
                        queue.put_nowait((other, pending))
                        break
            try:
                groups = await asyncio.to_thread(engine.generate, [r["messages"] for r, _ in batch], req, req.get("seed"))
                for (row, future), outputs in zip(batch, groups, strict=True):
                    stops = row.get("stop") or []
                    if isinstance(stops, str):
                        stops = [stops]
                    choices = []
                    for i, output in enumerate(outputs):
                        text, finish = output["text"], output["finish"]
                        offsets = [text.index(s) for s in stops if s and s in text]
                        if offsets:
                            text, finish = text[:min(offsets)], "stop"
                        choices.append(dict(index=i, message=dict(role="assistant", content=text), finish_reason=finish))
                    if not future.done():
                        future.set_result(dict(model=name, choices=choices))
            except Exception as exc:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(process())
        app.state.worker = task
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/v1/models")
    async def models():
        if app.state.worker.done():
            app.state.worker.result()
        return {"data": [{"id": name}]}

    @app.post("/v1/chat/completions")
    async def complete(body: dict):
        if body.get("model") != name:
            raise HTTPException(400, "Unknown model")
        if app.state.worker.done():
            app.state.worker.result()
        job = asyncio.get_running_loop().create_future()
        await queue.put((body, job))
        await asyncio.wait((job, app.state.worker), return_when=asyncio.FIRST_COMPLETED)
        if app.state.worker.done():
            app.state.worker.result()
        return await job
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("model", "tokenizer", "name", "port"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    uvicorn.run(app_for(args.model, args.tokenizer, args.name), host="127.0.0.1", port=int(args.port))
