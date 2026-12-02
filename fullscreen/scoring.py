"""Classify only complete, parseable scalar answers as correct or wrong."""

from fractions import Fraction
import re
import unicodedata

from spark_tutor.data import scalar
from src.utils.answers import extract_answer

PERCENT_TARGET = re.compile(
    r"what (?:percentage|percent)|as a percentage|percentage of .*? (?:is|are)|百分之几|百分比|百分率|增长率|折扣率",
    re.I,
)


def numeric(value):
    if (
        not value
        or len(value) > 128
        or any(c.isnumeric() and not c.isdecimal() for c in value)
    ):
        return None
    value = (
        unicodedata.normalize("NFKC", value)
        .strip()
        .strip("$")
        .strip()
        .replace(r"\%", "%")
    )
    pct = value.endswith("%")
    number = value[:-1] if pct else value
    if re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", number):
        number = number.replace(",", "")
    v = scalar(number)
    return v * Fraction(1, 100) if pct and v is not None else v


def classify(question, answer, response, finish):
    box = extract_answer(response)
    if finish != "stop":
        return box, "unknown"
    val, gold = numeric(box), numeric(answer)
    if val is None or gold is None:
        return box, "unknown"
    if val == gold:
        return box, "correct"
    if PERCENT_TARGET.search(question) and (val == 100 * gold or gold == 100 * val):
        return box, "unknown"
    return box, "wrong"
