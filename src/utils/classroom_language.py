"""Resolve the frozen question language consistently for all classroom roles."""


def prompt_path(configured_path: str, lang: str | None) -> str:
    if "{lang}" not in configured_path:
        return configured_path
    if lang not in ("en", "zh"):
        raise ValueError(f"Bilingual classroom requires a frozen lang of en or zh, received {lang!r}")
    return configured_path.replace("{lang}", lang)
