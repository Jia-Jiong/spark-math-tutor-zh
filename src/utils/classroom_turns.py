"""Classroom control tokens and the student's view of a chat."""
import re
import ast
import json

END = "<end_of_conversation>"
_PRIVATE_THOUGHT = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


def archived_field(value, expected_type, name):
    """Read a parquet container, a JSON value, or a legacy Python literal saved by pandas."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Invalid archived {name}") from exc
    if not isinstance(value, expected_type):
        # Arrow list columns read through pandas may be NumPy arrays.
        if expected_type is list and hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, expected_type):
            raise ValueError(f"Expected {expected_type.__name__} for archived {name}")
    return value


def teacher_closed(text: str) -> bool:
    """A teacher closes the class by placing its marker at the end of the public reply."""
    return _PRIVATE_THOUGHT.sub("", text).rstrip().endswith(END)


def visible_turn(text: str) -> str:
    return _PRIVATE_THOUGHT.sub("", text).replace(END, "")


def student_history(turns, draft_request, final_request=None):
    """Render chronological Qwen turns, including the user request preceding an opening draft."""
    history = []
    if turns and turns[0]["role"] == "student":
        history.append({"role": "user", "content": draft_request})
    for turn in turns:
        role = "assistant" if turn["role"] == "student" else "user"
        history.append({"role": role, "content": visible_turn(turn["content"])})
    if final_request is not None:
        if history and history[-1]["role"] == "user":
            # The final teacher turn and the request to solve are both user-side context.
            history[-1]["content"] += "\n\n" + final_request
        else:
            history.append({"role": "user", "content": final_request})
    return history
