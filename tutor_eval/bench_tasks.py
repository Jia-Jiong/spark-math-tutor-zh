"""Materialize the released teaching prompts, comparison responses and dimensions."""

import ast
import importlib.util
import json
import sys
from functools import cache

from .bench_assets import SPEC
from .io import fingerprint

TASKS = {
    "scaffolding_generation": 1150,
    "pedagogy_following": 1150,
    "scaffolding_generation_hard": 327,
    "pedagogy_following_hard": 327,
}
DIMS = (
    "mistake_identification",
    "mistake_location",
    "providing_guidance",
    "actionability",
)
MR_PROMPT = "You are a math tutor. Read the conversation and respond in English to the student's latest reasoning. Write only the next tutor reply."


@cache
def source_module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def math_items(name, upstream):
    import yaml
    from jinja2 import Template

    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from dataloaders.mathbridge import MathBridge

    cfg = yaml.safe_load((upstream / "configs" / (name + ".yaml")).read_text())
    template = Template(cfg["system_prompt"])
    rows = MathBridge(upstream / cfg["dataset_path"]).load()
    if len(rows) != TASKS[name]:
        raise ValueError(f"Unexpected official test count for {name}: {len(rows)}")
    return [
        {
            "id": f"{name}/{i}",
            "prompt": template.render(**x, shots=cfg["few_shot_samples"]),
            "stop": cfg["stop"],
            "problem": x["question"],
            "reference_solution": x["reference_solution"],
            "dialog_history": x["conversation_json"],
            "ground_truth_response": x["ground_truth_response"],
        }
        for i, x in enumerate(rows)
    ]


def mr_items(path):
    raw = json.loads(path.read_text())
    items = [
        {"id": x["conversation_id"], "history": x["conversation_history"]} for x in raw
    ]
    if (
        len(items) != SPEC["mrbench"]["count"]
        or len({x["id"] for x in items}) != len(items)
        or not all(x["history"].strip() for x in items)
    ):
        raise ValueError("Unexpected held-out MRBench histories")
    return items


def mr_rubrics(kit):
    # Read the released label definitions without importing any ML stack on the Mac.
    path = kit / "src/autoeval/utils/prompt.py"
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "BaseFormatter"
    )
    defs = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in cls.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("TASK_DEFINITIONS", "LABEL_DEFINITIONS")
    }
    return {
        dim: {
            "question": defs["TASK_DEFINITIONS"][dim],
            "labels": defs["LABEL_DEFINITIONS"][dim],
        }
        for dim in DIMS
    }


def history_id(rows):
    return fingerprint([(r["id"], r["history"]) for r in rows])
