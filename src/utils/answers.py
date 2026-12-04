"""Exact scalar training rewards and the frozen pilot screening comparator."""

import re

from spark_tutor.data import scalar


def literal_match(left, right):
    """The original 64-attempt pilot stores counts under this matching rule."""
    return str(left).strip().lower() == str(right).strip().lower()


def _rational(text):
    # NFKC can flatten unsupported superscripts such as 2² into the integer 22.
    text = text.replace("−", "-")
    if len(text) > 512 or not text.isascii():
        return None
    if text.startswith("$") and text.endswith("$") and text.count("$") == 2:
        text = text[1:-1].strip()
    percent = text.endswith("%")
    if percent:
        text = text.removesuffix(r"\%") if text.endswith(r"\%") else text[:-1]
    if re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    number = scalar(text)
    return number / 100 if percent and number is not None else number


def check_equal(given_answer, real_answer):
    if given_answer is None or real_answer is None:
        return False
    left, right = (str(x).strip() for x in (given_answer, real_answer))
    if not left or not right:
        return False
    if left.lower() == right.lower():
        return True

    value = _rational(left)
    return value is not None and value == _rational(right)


def extract_answer(solution):
    # Find the last occurrence of '\boxed{'
    last_boxed_start = solution.rfind("\\boxed{")
    if last_boxed_start == -1:
        return None  # No \boxed{} found

    # Start counting braces from the character after '\boxed{'
    start_index = last_boxed_start + len("\\boxed{")
    stack = [1]  # Initial brace count
    end_index = start_index

    # Iterate from start_index to find the matching closing brace
    for i in range(start_index, len(solution)):
        if solution[i] == "{":
            stack.append(1)
        elif solution[i] == "}":
            if stack:
                stack.pop()
                if not stack:
                    end_index = i
                    break

    if stack or end_index <= start_index:
        return None  # No matching closing brace found

    return solution[start_index:end_index]
