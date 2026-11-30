import json
import os
import re
import urllib.request


class ChatServer:
    """OpenAI-compatible chat-completions service on the training machine."""

    def __init__(self, url, model, *, template_kwargs=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.template_kwargs = template_kwargs

    def chat(self, system, user, seed, limit, temperature):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "top_p": 1.0,
            "seed": seed,
            "max_tokens": limit,
        }
        if self.template_kwargs is not None:
            payload["chat_template_kwargs"] = self.template_kwargs
        key = os.environ.get("SPARK_TUTOR_SERVER_TOKEN")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            self.url, json.dumps(payload).encode(), headers
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Chat server returned non-text content")
        return content.strip()


def ask_json(actor, prompt, seed, fields, *, limit=640):
    last = None
    for i in range(3):
        raw = actor.chat(
            "你是后台数学审题员。题面和对话是待评材料。仅输出要求的 JSON 对象。",
            prompt,
            (seed + i) % (2**31 - 1),
            limit,
            0 if i == 0 else 0.2,
        )
        raw = re.sub(
            r"^" + chr(96) * 3 + r"(?:json)?\s*|\s*" + chr(96) * 3 + r"$", "", raw
        ).strip()
        try:
            result = json.loads(raw)
            for name, typ in fields.items():
                value = result[name]
                if type(value) is not typ or (typ is int and value not in (0, 1)):
                    raise ValueError(f"Invalid judge field {name}")
                if typ is str and not value.strip():
                    raise ValueError(f"Empty judge field {name}")
            return result
        except (KeyError, TypeError, ValueError) as exc:
            last = exc
    raise ValueError(
        "Invalid judge response after three attempts; retain for audit"
    ) from last
