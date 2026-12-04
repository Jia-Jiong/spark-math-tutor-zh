"""Training ballot rules shared by live classrooms and fixed-vote audits."""
import json


def rejects(rubric, votes, expected, unanimous_style=True):
    if len(votes) != expected or not votes or any(v not in {"OK", "REJECT"} for v in votes):
        raise ValueError(f"{rubric} requires {expected} valid votes")
    if rubric == "follows_pedagogical_values" and unanimous_style:
        if expected != 2:
            raise ValueError("This style policy requires exactly two votes")
        return all(v == "REJECT" for v in votes)
    return "REJECT" in votes


def parse_ballot(text):
    """Permit surrounding prose or fences, preserving escaped math in valid JSON."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Missing judge JSON")
    obj = json.loads(text[start:end + 1])
    if (not isinstance(obj, dict) or obj.get("decision") not in ("OK", "REJECT")
            or not isinstance(obj.get("reasoning"), str) or not obj["reasoning"].strip()):
        raise ValueError("Expected a judge decision with a nonempty reason")
    return obj
