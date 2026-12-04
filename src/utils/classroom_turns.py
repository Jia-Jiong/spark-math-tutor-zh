"""Classroom control tokens and the student's view of a chat."""
import re

END = "<end_of_conversation>"
_PRIVATE_THOUGHT = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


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
